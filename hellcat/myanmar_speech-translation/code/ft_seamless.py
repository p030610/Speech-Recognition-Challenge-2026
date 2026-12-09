"""Hellcat / Myanmar: LoRA fine-tuning of SeamlessM4T v2 large for Myanmar ASR on the organizers' TRAIN split.

LoRA on the speech encoder (conformer attention + feed-forward) and the text decoder (self/cross attention + feed-forward).
Labels: "__mya__ <transcript> </s>" (the model prepends </s>, giving the same prefix as generate(tgt_lang="mya")).
Validation each epoch on my_val.json with the organizers' CER (both normalisations), decoding with a repetition guard.

  python ft_seamless.py --out runs/sm_lora1 --epochs 3
"""
import argparse, json, math, os, random, sys, time

import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mm_metrics import normalize_my

DATA = r"hellcat_data\t_mm\data"
NAME = "facebook/seamless-m4t-v2-large"


def collapse_loops(t, max_rep=2):
    """Cut runaway repetitions: any span of 1-12 words repeated more than max_rep times in a row is kept max_rep times."""
    w = t.split()
    out = []
    i = 0
    while i < len(w):
        cut = False
        for n in range(1, 13):
            seg = w[i:i + n]
            if len(seg) < n:
                break
            k = 1
            while w[i + k * n: i + (k + 1) * n] == seg:
                k += 1
            if k > max_rep:
                out += seg * max_rep
                i += k * n
                cut = True
                break
        if not cut:
            out.append(w[i])
            i += 1
    return " ".join(out)


def load(path, speed=1.0):
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    if speed != 1.0:
        from math import gcd
        from scipy.signal import resample_poly
        tgt = int(round(sr / speed))
        g = gcd(sr, tgt)
        x = resample_poly(x, tgt // g, sr // g).astype(np.float32)
    return x


@torch.no_grad()
def transcribe(m, proc, paths, durs, bs=6, beams=4, guard=True):
    m.eval()
    out = [None] * len(paths)
    order = sorted(range(len(paths)), key=lambda i: -durs[i])
    for k in range(0, len(order), bs):
        idx = order[k:k + bs]
        aud = [load(paths[i]) for i in idx]
        inp = proc(audios=aud, sampling_rate=16000, return_tensors="pt", padding=True).to("cuda")
        inp["input_features"] = inp["input_features"].to(m.dtype)
        kw = {}
        if guard:
            kw["max_new_tokens"] = int(min(256, 12 + 14 * max(durs[i] for i in idx)))
            kw["no_repeat_ngram_size"] = 6
        o = m.generate(**inp, tgt_lang="mya", num_beams=beams, **({"max_new_tokens": 256} | kw))
        for i, t in zip(idx, proc.batch_decode(o, skip_special_tokens=True)):
            out[i] = collapse_loops(t.strip()) if guard else t.strip()
    return out


def cer_report(rows, hyps):
    import jiwer
    res = {}
    for lang in ("en", "ko"):
        res[lang] = jiwer.cer([normalize_my(r["my"], lang) for r in rows], [normalize_my(h, lang) for h in hyps])
    by = {}
    for s in sorted({r["source"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["source"] == s]
        by[s] = jiwer.cer([normalize_my(rows[i]["my"], "ko") for i in idx], [normalize_my(hyps[i], "ko") for i in idx])
    return res, by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--grad_acc", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--max_sec", type=float, default=20)
    ap.add_argument("--speed_p", type=float, default=0.3)
    ap.add_argument("--zeroshot_val", action="store_true", help="only score the base model on validation with the repetition guard")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train.log"), "a", encoding="utf-8")

    def say(*s):
        line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in s)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    random.seed(0)
    torch.manual_seed(0)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText
    proc = AutoProcessor.from_pretrained(NAME)
    m = SeamlessM4Tv2ForSpeechToText.from_pretrained(NAME, torch_dtype=torch.bfloat16).cuda()
    va = json.load(open(os.path.join(DATA, "my_val.json"), encoding="utf-8"))

    def validate(tag):
        hyps = transcribe(m, proc, [r["audio"] for r in va], [r["dur"] for r in va])
        res, by = cer_report(va, hyps)
        json.dump({r["id"]: {"asr": h} for r, h in zip(va, hyps)}, open(os.path.join(a.out, "val_asr_%s.json" % tag), "w", encoding="utf-8"), ensure_ascii=False)
        say("VAL %s | CER(en norm) %.4f CER(ko norm) %.4f | %s" % (tag, res["en"], res["ko"], " ".join("%s %.3f" % (k[:6], v) for k, v in by.items())))

    if a.zeroshot_val:
        validate("base_guard")
        return
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.config.use_cache = False
    tgt = (r"(speech_encoder\.encoder\.layers\.\d+\.(self_attn\.linear_(q|k|v|out)|ffn[12]\.(intermediate|output)_dense)"
           r"|speech_encoder\.adapter\.layers\.\d+\.self_attn\.linear_(q|k|v|out)"
           r"|text_decoder\.layers\.\d+\.(self_attn|cross_attention)\.(q|k|v|out)_proj|text_decoder\.layers\.\d+\.ffn\.fc[12])")
    m = get_peft_model(m, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, target_modules=tgt))
    m.print_trainable_parameters()
    tr = [r for r in json.load(open(os.path.join(DATA, "my_train.json"), encoding="utf-8")) if r["dur"] <= a.max_sec and r["my"].strip()]
    say("args", json.dumps(vars(a)), "| train rows", len(tr), "hours %.1f" % (sum(r["dur"] for r in tr) / 3600))
    tok = proc.tokenizer
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps = a.epochs * math.ceil(len(tr) / a.bs / a.grad_acc)
    warm = max(20, steps // 25)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))
    say("optimizer steps %d" % steps)
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        m.train()
        random.shuffle(tr)
        tr.sort(key=lambda r: r["dur"] // 2)
        chunks = [tr[i:i + a.bs] for i in range(0, len(tr), a.bs)]
        random.shuffle(chunks)
        run, micro = 0.0, 0
        for ch in chunks:
            aud = [load(r["audio"], random.choice([0.9, 0.95, 1.05, 1.1]) if random.random() < a.speed_p else 1.0) for r in ch]
            inp = proc(audios=aud, sampling_rate=16000, return_tensors="pt", padding=True)
            lab = tok(text_target=[r["my"] for r in ch], tgt_lang="mya", return_tensors="pt", padding=True, truncation=True, max_length=256)["input_ids"][:, 1:]
            lab[lab == tok.pad_token_id] = -100
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = m(input_features=inp["input_features"].cuda().to(torch.bfloat16), attention_mask=inp["attention_mask"].cuda(), labels=lab.cuda()).loss
            (loss / a.grad_acc).backward()
            run += loss.item()
            micro += 1
            if micro % a.grad_acc == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 25 == 0:
                    el = time.time() - t0
                    say("epoch %d step %d/%d | loss %.4f | left %.0f min | gpu %.1f GB" % (ep + 1, step, steps, run / micro, (steps - step) * el / step / 60,
                                                                                     torch.cuda.max_memory_allocated() / 2 ** 30))
        m.save_pretrained(os.path.join(a.out, "lora_ep%d" % (ep + 1)))
        m.config.use_cache = True
        validate("ep%d" % (ep + 1))
        m.config.use_cache = False
    say("EXIT")


if __name__ == "__main__":
    main()
