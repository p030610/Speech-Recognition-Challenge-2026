"""Inference on the host's eval set, one utterance at a time (batch 1, GPU).

The GPU is shared and each process may hold only a small part of it, so the pipeline runs as
separate stages, one process after another.  Every stage is timed per utterance at batch 1 with
the GPU synchronized before and after; the reported latency of an utterance is the SUM of its
stage times (the stages are strictly sequential, so the sum is what one process would take).

  # stage 1: one run per ASR engine  -> results/stage_asr_<engine>.jsonl  {id, hyp, ms}
  python infer_e2e.py --stage asr --engine turbo --repo <host repo>
  python infer_e2e.py --stage asr --engine qwen  --repo <host repo>
  # stage 2: classifiers on the transcripts -> results/preds_<name>.jsonl (format of evaluation/evaluate.py)
  python infer_e2e.py --stage clf --repo <host repo> --config out/config.json --ckpt ckpt --name hellcat_cascade

Timed work per utterance
  asr: read FLAC -> log-mel / audio features -> decode -> text
  clf: normalize + tokenize every transcript -> every classifier -> mean of the probabilities
       -> temperature -> top-1 intent
This script does NOT compute accuracy.  The asr stage reads only `id` and `audio` from eval.jsonl.
The clf stage copies `intent` and `utt` into the output as `gold` / `ref` because the host's
evaluate.py needs them; they are not used for anything else.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from slu_common import cap_gpu, load_audio, make_asr, normalize_text, read_jsonl, write_jsonl

cap_gpu()


def stage_asr(args, rows, root, out_dir):
    asr = make_asr(args.engine)
    for r in rows[: args.warmup]:      # warm-up, not timed (same as the host baseline)
        asr.transcribe([load_audio(root / r["audio"])])
    out = []
    for i, r in enumerate(rows):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        hyp = asr.transcribe([load_audio(root / r["audio"])])[0]
        torch.cuda.synchronize(); ms = (time.perf_counter() - t0) * 1000
        out.append({"id": r["id"], "hyp": hyp, "ms": round(ms, 2)})
        if i % 100 == 0:
            print(f"{i}/{len(rows)}", flush=True)
    path = out_dir / f"stage_asr_{args.engine}.jsonl"
    write_jsonl(path, out)
    lat = np.array([o["ms"] for o in out])
    print(f"[done] asr {args.engine}: {len(out)} rows -> {path} | median {np.median(lat):.1f} ms "
          f"| peak GPU reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)


def stage_clf(args, rows, repo, out_dir):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    cfg = json.loads(Path(args.config).read_text())
    labels = json.load(open(repo / "data" / "labels.json", encoding="utf-8"))
    dev = "cuda"
    stage = {e: {r["id"]: r for r in read_jsonl(out_dir / f"stage_asr_{e}.jsonl")} for e in cfg["engines"]}
    clfs = []
    for tag in cfg["models"]:
        d = Path(args.ckpt) / tag
        tok = AutoTokenizer.from_pretrained(d)
        m = AutoModelForSequenceClassification.from_pretrained(d, torch_dtype=torch.float16).to(dev).eval()
        assert [m.config.id2label[i] for i in range(len(labels))] == labels
        clfs.append((tok, m))
    T = float(cfg.get("temperature", 1.0))

    @torch.no_grad()
    def run(hyps):
        texts = [normalize_text(h) for h in hyps]
        ps = []
        for tok, m in clfs:
            enc = tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
            ps.append(torch.softmax(m(**enc).logits.float(), -1))
        p = torch.cat(ps).mean(0)
        if T != 1.0:
            p = p.clamp_min(1e-12).pow(1.0 / T)
            p = p / p.sum()
        return p.cpu().numpy()

    for r in rows[: args.warmup]:
        run([stage[e][r["id"]]["hyp"] for e in cfg["engines"]])
    out = []
    for r in rows:
        hyps = {e: stage[e][r["id"]]["hyp"] for e in cfg["engines"]}
        torch.cuda.synchronize(); t0 = time.perf_counter()
        p = run(list(hyps.values()))
        torch.cuda.synchronize(); ms_clf = (time.perf_counter() - t0) * 1000
        ms_asr = {e: stage[e][r["id"]]["ms"] for e in cfg["engines"]}
        o = {"id": r["id"], "gold": r["intent"], "pred": labels[int(p.argmax())],
             "conf": float(p.max()), "probs": [round(float(x), 5) for x in p],
             "latency_ms": round(sum(ms_asr.values()) + ms_clf, 2),
             "ref": r["utt"], "hyp": hyps[cfg.get("cer_engine", cfg["engines"][0])],
             "latency_parts_ms": {**{f"asr_{e}": v for e, v in ms_asr.items()}, "clf": round(ms_clf, 2)}}
        for e, h in hyps.items():
            o[f"hyp_{e}"] = h
        out.append(o)
    path = out_dir / f"preds_{args.name}.jsonl"
    write_jsonl(path, out)
    lat = np.array([o["latency_ms"] for o in out])
    print(f"[done] clf: {len(out)} rows -> {path} | latency (sum of stages) median {np.median(lat):.1f} ms, "
          f"p90 {np.percentile(lat, 90):.1f} ms | peak GPU reserved "
          f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["asr", "clf"])
    ap.add_argument("--engine", default="turbo")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--config", default="out/config.json")
    ap.add_argument("--ckpt", default="ckpt")
    ap.add_argument("--name", default="hellcat_cascade")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--warmup", type=int, default=3)
    args = ap.parse_args()
    repo = Path(args.repo)
    rows = read_jsonl(repo / "data" / "eval" / "eval.jsonl")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "asr":
        stage_asr(args, [{"id": r["id"], "audio": r["audio"]} for r in rows], repo, out_dir)
    else:
        stage_clf(args, rows, repo, out_dir)


if __name__ == "__main__":
    main()
