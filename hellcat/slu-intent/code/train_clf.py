"""Train text intent classifiers (one architecture per process) and write class probabilities.

Jobs, run in the order given with --jobs:
  text    train on MASSIVE ko-KR `train` text only (optionally several seeds, --save_text keeps them)
            -> probabilities for every audio-train utterance (gold text and each ASR transcript)
  cv      K speaker-disjoint folds over the audio-train split; each fold model is trained on
          text-train + the OTHER folds' texts (gold + ASR transcripts)
            -> out-of-fold probabilities for every audio-train utterance
  final   train on text-train + all audio-train texts (gold + ASR transcripts), fixed schedule,
          no model selection -> saves an fp16 checkpoint used by infer_e2e.py

Nothing here reads the eval set.  All runs use the last epoch of a fixed schedule, so the
out-of-fold numbers describe the same recipe as the final model.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from slu_common import cap_gpu, normalize_text, read_jsonl

cap_gpu()
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def predict(model, tok, texts, bs=128):
    model.eval()
    out = []
    for i in range(0, len(texts), bs):
        enc = tok([normalize_text(t) for t in texts[i:i + bs]], padding=True, truncation=True,
                  max_length=64, return_tensors="pt").to(DEV)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            logits = model(**enc).logits
        out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def train(args, pairs, labels, l2i, tok, seed, on_epoch=None):
    """pairs: list of (text, intent). Returns the model after the last epoch."""
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=l2i,
        cache_dir=args.cache).to(DEV)
    if args.freeze_emb:
        for p in model.base_model.embeddings.word_embeddings.parameters():
            p.requires_grad = False
    if args.train_top > 0:
        # Small GPU footprint: only the top N encoder layers (+ head) are trained.  The embeddings and
        # the lower layers are frozen and kept in fp16, so they need no gradients or optimizer state.
        enc = model.base_model
        layers = enc.encoder.layer
        for m in [enc.embeddings] + list(layers[: len(layers) - args.train_top]):
            for p in m.parameters():
                p.requires_grad = False
            m.half()

    def collate(batch):
        enc = tok([normalize_text(t) for t, _ in batch], padding=True, truncation=True,
                  max_length=64, return_tensors="pt")
        enc["labels"] = torch.tensor([l2i[y] for _, y in batch])
        return enc

    dl = torch.utils.data.DataLoader(pairs, batch_size=args.bs, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.01)
    total = len(dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for batch in dl:
            batch = {k: v.to(DEV) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                loss = model(**batch).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); n += 1
        msg = f"  ep{ep} loss {tot / n:.4f} {time.time() - t0:.0f}s"
        if on_epoch:
            msg += " | " + on_epoch(model)
        print(msg, flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--jobs", default="text,cv,final")
    ap.add_argument("--engines", default="turbo,qwen")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", default="", help="comma list; runs the `text` job once per seed (tag gets _s<seed>)")
    ap.add_argument("--save_text", action="store_true",
                    help="keep the text-only model(s) and save them as fp16 checkpoints at the end")
    ap.add_argument("--drop_cache", action="store_true",
                    help="delete the downloaded pretrained encoder before saving (disk is tight)")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--freeze_emb", action="store_true")
    ap.add_argument("--train_top", type=int, default=0,
                    help="train only the top N encoder layers (0 = all); the rest is frozen in fp16")
    ap.add_argument("--extra_text", default="", help="comma list of extra MASSIVE `train` jsonl files")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out")
    ap.add_argument("--ckpt", default="ckpt")
    ap.add_argument("--cache", default="pt", help="download folder for the pretrained encoder")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    (out / "probs").mkdir(parents=True, exist_ok=True)

    labels = sorted({r["intent"] for r in read_jsonl(data / "text" / "train.jsonl")})
    l2i = {l: i for i, l in enumerate(labels)}
    base = [(r["utt"], r["intent"]) for r in read_jsonl(data / "text" / "train.jsonl")]
    for f in [x for x in args.extra_text.split(",") if x]:
        base += [(r["utt"], r["intent"]) for r in read_jsonl(f)]
    at = read_jsonl(data / "train_audio" / "train.jsonl")          # audio-train split (1,338 utt.)
    engines = [e for e in args.engines.split(",") if e]
    hyp = {e: {r["id"]: r["hyp"] for r in read_jsonl(out / "asr" / f"train_audio.{e}.jsonl")}
           for e in engines}
    variants = ["gold"] + engines
    text_of = {"gold": [r["utt"] for r in at], **{e: [hyp[e][r["id"]] for r in at] for e in engines}}
    y = np.array([l2i[r["intent"]] for r in at])
    ids = [r["id"] for r in at]

    # speaker-disjoint folds, deterministic
    from sklearn.model_selection import GroupKFold
    fold = np.zeros(len(at), dtype=int)
    for k, (_, te) in enumerate(GroupKFold(n_splits=args.folds).split(at, groups=[r["speaker"] for r in at])):
        fold[te] = k
    (out / "folds.json").write_text(json.dumps({i: int(f) for i, f in zip(ids, fold)}))

    def at_pairs(mask):
        """gold + ASR texts of the selected audio-train rows (duplicates after normalization dropped)."""
        pairs = []
        for i in np.where(mask)[0]:
            seen = set()
            for v in variants:
                t = normalize_text(text_of[v][i])
                if t and t not in seen:
                    seen.add(t)
                    pairs.append((t, at[i]["intent"]))
        return pairs

    tok = AutoTokenizer.from_pretrained(args.model, cache_dir=args.cache)
    print(f"== {args.tag}: {args.model} lr {args.lr} ep {args.epochs} base {len(base)}", flush=True)

    def acc_str(model, idx):
        return " ".join(f"{v} {(predict(model, tok, [text_of[v][i] for i in idx]).argmax(-1) == y[idx]).mean():.4f}"
                        for v in variants)

    kept = []
    for job in args.jobs.split(","):
        if job == "text":
            allidx = np.arange(len(at))
            seeds = [int(x) for x in args.seeds.split(",") if x] or [args.seed]
            for sd in seeds:
                tag = f"{args.tag}_s{sd}" if args.seeds else args.tag
                print(f"[text] text-train only, seed {sd} -> {tag}", flush=True)
                model = train(args, base, labels, l2i, tok, sd, on_epoch=lambda m: acc_str(m, allidx))
                probs = {v: predict(model, tok, text_of[v]) for v in variants}
                np.savez(out / "probs" / f"{tag}.text.npz", ids=np.array(ids), y=y, **probs)
                if args.save_text:
                    kept.append((tag, sd, model.half().cpu()))
                del model; torch.cuda.empty_cache()
        elif job == "cv":
            probs = {v: np.zeros((len(at), len(labels)), dtype=np.float32) for v in variants}
            for k in range(args.folds):
                te = np.where(fold == k)[0]
                pairs = base + at_pairs(fold != k)
                print(f"[cv fold {k}] train {len(pairs)} held-out {len(te)}", flush=True)
                model = train(args, pairs, labels, l2i, tok, args.seed)
                for v in variants:
                    probs[v][te] = predict(model, tok, [text_of[v][i] for i in te])
                print("  held-out acc: " + " ".join(
                    f"{v} {(probs[v][te].argmax(-1) == y[te]).mean():.4f}" for v in variants), flush=True)
                del model; torch.cuda.empty_cache()
            np.savez(out / "probs" / f"{args.tag}.cv.npz", ids=np.array(ids), y=y, fold=fold, **probs)
            print("[cv] out-of-fold acc: " + " ".join(
                f"{v} {(probs[v].argmax(-1) == y).mean():.4f}" for v in variants), flush=True)
        elif job == "final":
            pairs = base + at_pairs(np.ones(len(at), dtype=bool))
            print(f"[final] train {len(pairs)}", flush=True)
            model = train(args, pairs, labels, l2i, tok, args.seed)
            dst = Path(args.ckpt) / args.tag
            model.half().save_pretrained(dst); tok.save_pretrained(dst)
            (dst / "train_info.json").write_text(json.dumps(vars(args), indent=1))
            print(f"  saved fp16 -> {dst}", flush=True)
            del model; torch.cuda.empty_cache()
    if kept:
        if args.drop_cache:
            import shutil
            d = Path(args.cache) / ("models--" + args.model.replace("/", "--"))
            shutil.rmtree(d, ignore_errors=True)
            print(f"  removed pretrained download {d}", flush=True)
        for tag, sd, model in kept:
            dst = Path(args.ckpt) / tag
            model.save_pretrained(dst); tok.save_pretrained(dst)
            (dst / "train_info.json").write_text(json.dumps({**vars(args), "seed": sd, "job": "text"}, indent=1))
            print(f"  saved fp16 -> {dst}", flush=True)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
