"""Hellcat: LoRA fine-tuning of Qwen3-ASR-1.7B on a 12 GB GPU (language model only; the audio encoder stays frozen).

Input jsonl rows: {"audio": wav path, "text": target transcript, "speed": optional list of speed factors}.
The target is trained in Qwen3-ASR's own output format ("language Korean<asr_text>" + transcript), with the same
prompt construction as the official fine-tuning script (Qwen3-ASR/finetuning/qwen3_asr_sft.py).
At the end the LoRA weights are merged and a full checkpoint is written that qwen_asr can load directly.

  python train_lora.py --train train.jsonl --dev dev.jsonl --out runs/x --epochs 3
"""
import argparse, json, math, os, random, shutil, time

import numpy as np
import soundfile as sf
import torch

LANG_PREFIX = "language Korean<asr_text>"


def load_audio(path, speed=1.0):
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    if sr != 16000 or speed != 1.0:
        from math import gcd
        from scipy.signal import resample_poly
        tgt = int(round(16000 / speed))
        g = gcd(sr, tgt)
        x = resample_poly(x, tgt // g, sr // g).astype(np.float32)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-ASR-1.7B")
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad_acc", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--speed_p", type=float, default=0.3)
    ap.add_argument("--max_sec", type=float, default=20)
    ap.add_argument("--lang_prefix", default=LANG_PREFIX)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt_grad", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train.log"), "a", encoding="utf-8")

    def say(*s):
        line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in s)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, get_peft_model
    from qwen_asr import Qwen3ASRModel
    base_dir = snapshot_download(a.base)
    w = Qwen3ASRModel.from_pretrained(base_dir, dtype=torch.bfloat16, device_map=None)
    model, proc = w.model, w.processor
    model.cuda()
    thinker = model.thinker
    for p in thinker.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.05,
                     target_modules=r".*model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)")
    thinker = get_peft_model(thinker, cfg)
    thinker.print_trainable_parameters()
    try:
        thinker.base_model.model.config.use_cache = False
    except Exception:
        pass

    rows = [json.loads(l) for l in open(a.train, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if r.get("dur", 0) <= a.max_sec]
    say("args", json.dumps(vars(a)), "| train rows", len(rows))
    prefix = proc.apply_chat_template([[{"role": "system", "content": ""}, {"role": "user", "content": [{"type": "audio", "audio": None}]}]],
                                      add_generation_prompt=True, tokenize=False)[0]
    eos = proc.tokenizer.eos_token

    def make_batch(rs):
        auds = []
        for r in rs:
            sp = random.choice([0.9, 0.95, 1.05, 1.1]) if random.random() < a.speed_p else 1.0
            auds.append(load_audio(r["audio"], sp))
        full = [prefix + a.lang_prefix + r["text"] + eos for r in rs]
        fi = proc(text=full, audio=auds, return_tensors="pt", padding=True, truncation=False)
        pi = proc(text=[prefix] * len(rs), audio=auds, return_tensors="pt", padding=True, truncation=False)
        labels = fi["input_ids"].clone()
        for i, pl in enumerate(pi["attention_mask"].sum(1).tolist()):
            labels[i, :pl] = -100
        labels[fi["attention_mask"] == 0] = -100
        fi["labels"] = labels
        return {k: (v.cuda().to(torch.bfloat16) if v.is_floating_point() else v.cuda()) for k, v in fi.items()}

    if a.ckpt_grad:
        thinker.base_model.model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        thinker.base_model.model.model.enable_input_require_grads()
    params = [p for p in thinker.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = int(math.ceil(len(rows) / a.bs * a.epochs / a.grad_acc))
    warm = max(10, steps // 30)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    say("optimizer steps %d (batch %d x grad_acc %d)" % (steps, a.bs, a.grad_acc))
    thinker.train()
    step, micro, t0, run = 0, 0, time.time(), 0.0
    order = []
    while step < steps:
        if not order:
            order = list(range(len(rows)))
            random.shuffle(order)
            order.sort(key=lambda i: rows[i].get("dur", 0) // 2)          # bucket by length, shuffled inside a bucket
            chunks = [order[i:i + a.bs] for i in range(0, len(order), a.bs)]
            random.shuffle(chunks)
            order = [c for c in chunks]
        b = make_batch([rows[i] for i in order.pop()])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = thinker(input_ids=b["input_ids"], attention_mask=b["attention_mask"], input_features=b["input_features"],
                          feature_attention_mask=b["feature_attention_mask"], labels=b["labels"])
        (out.loss / a.grad_acc).backward()
        run += out.loss.item()
        micro += 1
        if micro % a.grad_acc == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0:
                el = time.time() - t0
                say("step %d/%d | loss %.4f | lr %.2e | left %.0f min | gpu %.1f GB" % (step, steps, run / (25 * a.grad_acc), sched.get_last_lr()[0],
                                                                                     (steps - step) * el / step / 60, torch.cuda.max_memory_allocated() / 2 ** 30))
                run = 0.0
    say("training done, saving the LoRA adapter, then merging")
    thinker.save_pretrained(os.path.join(a.out, "lora"))
    merged = thinker.merge_and_unload()
    model.thinker = merged
    ck = os.path.join(a.out, "merged")
    os.makedirs(ck, exist_ok=True)
    # the base checkpoint's generation_config (temperature with do_sample=False) fails the save-time validation:
    # write the weights with safetensors directly and copy every config file from the base checkpoint unchanged
    from safetensors.torch import save_file
    sd = {k: v.detach().to("cpu").contiguous() for k, v in model.state_dict().items()}
    shards, cur, size = [], {}, 0
    for k, v in sd.items():
        cur[k] = v
        size += v.numel() * v.element_size()
        if size > 2 * 2 ** 30:
            shards.append(cur)
            cur, size = {}, 0
    if cur:
        shards.append(cur)
    index = {"metadata": {"total_size": sum(v.numel() * v.element_size() for v in sd.values())}, "weight_map": {}}
    for i, sh in enumerate(shards):
        fn = "model-%05d-of-%05d.safetensors" % (i + 1, len(shards))
        save_file(sh, os.path.join(ck, fn), metadata={"format": "pt"})
        for k in sh:
            index["weight_map"][k] = fn
    json.dump(index, open(os.path.join(ck, "model.safetensors.index.json"), "w"), indent=1)
    for fn in ["config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json", "tokenizer_config.json", "tokenizer.json",
               "special_tokens_map.json", "chat_template.json", "merges.txt", "vocab.json"]:
        src = os.path.join(base_dir, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(ck, fn))
    say("EXIT saved", ck)


if __name__ == "__main__":
    main()
