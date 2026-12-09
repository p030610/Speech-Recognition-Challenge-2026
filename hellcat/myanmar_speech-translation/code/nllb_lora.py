"""Hellcat / Myanmar: LoRA fine-tuning of NLLB-200 on the organizers' TRAIN translation pairs (Myanmar -> English and
Myanmar -> Korean in one model, target language chosen by the forced first token, as in NLLB).

Train: my_train.json (held-out validation rows and their sentences excluded by mm_prep.py).  Source = gold Myanmar
transcript; with --noisy <preds json>, ASR outputs for train rows are added as extra sources (robustness to ASR errors).
Validation each epoch on my_val.json, source = Seamless ASR output (what the test will see), organizers' metrics.

  python nllb_lora.py --model facebook/nllb-200-distilled-1.3B --out runs/nllb_lora1 --epochs 3
"""
import argparse, json, math, os, random, sys, time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mm_metrics import report

DATA = r"hellcat_data\t_mm\data"
RUNS = r"hellcat_data\t_mm\runs"
TGT = {"en": "eng_Latn", "ko": "kor_Hang"}


def translate(m, tok, srcs, tgt, bs=4, beams=4):
    out = [None] * len(srcs)
    order = sorted(range(len(srcs)), key=lambda i: -len(srcs[i]))
    m.eval()
    for k in range(0, len(order), bs):
        idx = order[k:k + bs]
        inp = tok([srcs[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=200).to("cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            o = m.generate(**inp, forced_bos_token_id=tok.convert_tokens_to_ids(TGT[tgt]), num_beams=beams, max_new_tokens=200)
        for i, t in zip(idx, tok.batch_decode(o, skip_special_tokens=True)):
            out[i] = t.strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/nllb-200-distilled-1.3B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--val_src", default=os.path.join(RUNS, "seamless_val.json"))
    ap.add_argument("--noisy", default="")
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
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, src_lang="mya_Mymr")
    m = AutoModelForSeq2SeqLM.from_pretrained(a.model, torch_dtype=torch.bfloat16).cuda()
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.enable_input_require_grads()
    m.config.use_cache = False
    m = get_peft_model(m, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]))
    m.print_trainable_parameters()
    tr = json.load(open(os.path.join(DATA, "my_train.json"), encoding="utf-8"))
    va = json.load(open(os.path.join(DATA, "my_val.json"), encoding="utf-8"))
    pairs = [(r["my"], r[t], t) for r in tr for t in ("en", "ko") if r.get(t, "").strip() and r["my"].strip()]
    if a.noisy:
        P = json.load(open(a.noisy, encoding="utf-8"))
        pairs += [(P[r["id"]]["asr"], r[t], t) for r in tr if r["id"] in P for t in ("en", "ko") if r.get(t, "").strip()]
    say("args", json.dumps(vars(a)), "| pairs", len(pairs))
    vsrc = json.load(open(a.val_src, encoding="utf-8"))
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = a.epochs * math.ceil(len(pairs) / a.bs)
    warm = max(20, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))

    def evaluate(tag):
        m.config.use_cache = True
        srcs = [vsrc[r["id"]]["asr"] for r in va]
        preds = {r["id"]: {"asr": vsrc[r["id"]]["asr"]} for r in va}
        for t in ("en", "ko"):
            for r, h in zip(va, translate(m, tok, srcs, t)):
                preds[r["id"]][t] = h
        json.dump(preds, open(os.path.join(a.out, "val_%s.json" % tag), "w", encoding="utf-8"), ensure_ascii=False)
        rep = report(va, preds, "%s %s" % (os.path.basename(a.out), tag))
        m.config.use_cache = False
        say("VAL %s | en BLEU %.2f chrF++ %.2f | ko BLEU %.2f chrF++ %.2f" % (tag, rep["en"]["bleu"], rep["en"]["chrf++"], rep["ko"]["bleu"], rep["ko"]["chrf++"]))

    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        m.train()
        random.shuffle(pairs)
        pairs.sort(key=lambda p: len(p[0]) // 40)
        chunks = [pairs[i:i + a.bs] for i in range(0, len(pairs), a.bs)]
        random.shuffle(chunks)
        tot = 0.0
        for k, ch in enumerate(chunks):
            losses = []
            for t in ("en", "ko"):
                sub = [p for p in ch if p[2] == t]
                if not sub:
                    continue
                tok.tgt_lang = TGT[t]
                b = tok([p[0] for p in sub], text_target=[p[1] for p in sub], return_tensors="pt", padding=True, truncation=True, max_length=160).to("cuda")
                b["labels"][b["labels"] == tok.pad_token_id] = -100
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    losses.append(m(**b).loss * len(sub) / len(ch))
            loss = sum(losses)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            tot += loss.item()
            if step % 100 == 0:
                el = time.time() - t0
                say("epoch %d step %d/%d | loss %.4f | left %.0f min" % (ep + 1, step, steps, tot / (k + 1), (steps - step) * el / step / 60))
        evaluate("ep%d" % (ep + 1))
        m.save_pretrained(os.path.join(a.out, "lora_ep%d" % (ep + 1)))
    say("EXIT")


if __name__ == "__main__":
    main()
