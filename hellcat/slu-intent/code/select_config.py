"""Pick the inference setting using the audio-train split only (never the eval set).

  python select_config.py --sources klueB:cv,klueL_s42:text,klueL_s43:text,xlmrL_s42:text

Each source is out/probs/<tag>.<kind>.npz written by train_clf.py, holding class probabilities
for the 1,338 audio-train utterances (gold text and each ASR transcript):
  text : the classifier was trained on MASSIVE `train` text only, so it has never seen these utterances
  cv   : out-of-fold probabilities (speaker-disjoint folds) of a classifier that also trains on audio-train texts
Candidates = (which classifiers are averaged) x (which ASR transcripts are averaged), equal weights.
Rule fixed before looking at results: take the best accuracy; among candidates within 0.15 points
(2 utterances) of the best, take the one that averages the most members.
A temperature is then fitted (NLL) on the same probabilities.  Result -> out/config.json
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


def acc(p, y):
    return float((p.argmax(-1) == y).mean())


def macro_f1(p, y):
    from sklearn.metrics import f1_score
    return float(f1_score(y, p.argmax(-1), labels=sorted(set(y.tolist())), average="macro", zero_division=0))


def temper(p, T):
    q = np.power(np.clip(p, 1e-12, 1.0), 1.0 / T)
    return q / q.sum(-1, keepdims=True)


def nll(p, y, T):
    return float(-np.log(temper(p, T)[np.arange(len(y)), y]).mean())


def ece(p, y, n_bins=15):
    conf, correct = p.max(-1), (p.argmax(-1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", required=True)
    ap.add_argument("--engines", default="qwen,turbo")
    ap.add_argument("--cer_engine", default="qwen", help="engine whose transcript goes into `hyp` (lower audio-train CER)")
    ap.add_argument("--out", default="out")
    args = ap.parse_args()
    out = Path(args.out)
    engines = args.engines.split(",")
    P = {}
    for src in args.sources.split(","):
        tag, kind = src.split(":")
        P[tag] = np.load(out / "probs" / f"{tag}.{kind}.npz")
    y = next(iter(P.values()))["y"]
    ids = next(iter(P.values()))["ids"]
    for z in P.values():
        assert (z["ids"] == ids).all() and (z["y"] == y).all()

    print(f"single classifiers on audio-train (n={len(y)}):")
    for t, z in P.items():
        print(f"  {t:10s} " + "  ".join(f"{v} {acc(z[v], y):.4f}" for v in ["gold"] + engines))

    cands = []
    for nm in range(1, len(P) + 1):
        for ms in itertools.combinations(list(P), nm):
            for ne in range(1, len(engines) + 1):
                for es in itertools.combinations(engines, ne):
                    p = np.mean([P[m][e] for m in ms for e in es], axis=0)
                    cands.append({"acc": acc(p, y), "size": len(ms) * len(es), "models": ms, "engines": es, "p": p})
    cands.sort(key=lambda c: (c["acc"], c["size"]), reverse=True)
    print("candidates (accuracy on audio-train):")
    for c in cands[:25]:
        print(f"  {c['acc']:.4f}  models={'+'.join(c['models'])}  asr={'+'.join(c['engines'])}")
    best = cands[0]["acc"]
    near = [c for c in cands if c["acc"] >= best - 0.0015]
    ch = max(near, key=lambda c: (c["size"], c["acc"]))
    p = ch["p"]
    Ts = np.arange(0.5, 2.51, 0.05)
    T = float(Ts[int(np.argmin([nll(p, y, t) for t in Ts]))])
    print(f"chosen: models={ch['models']} asr={ch['engines']}  acc {ch['acc']:.4f} macroF1 {macro_f1(p, y):.4f}  "
          f"T={T:.2f}  ECE before {ece(p, y):.4f} after {ece(temper(p, T), y):.4f}")
    cfg = {"models": list(ch["models"]), "engines": list(ch["engines"]),
           "cer_engine": args.cer_engine if args.cer_engine in ch["engines"] else ch["engines"][0],
           "temperature": round(T, 2), "audio_train_accuracy": round(ch["acc"], 4),
           "audio_train_macro_f1": round(macro_f1(p, y), 4), "n_audio_train": int(len(y)),
           "sources": args.sources}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print("->", out / "config.json")


if __name__ == "__main__":
    main()
