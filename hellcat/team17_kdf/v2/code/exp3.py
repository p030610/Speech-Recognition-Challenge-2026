"""Hellcat / KDF v2: can the false-alarm / miss trade-off be improved?  TRAIN + DEV only, eval never touched.

Fold without_qwen3_tts (the hard one).  Per seed the model is fit on 80 % of the train speakers. The check pool is
dev (20 speakers) + the 20 % train speakers left out of the fit (their Qwen3-TTS files are unseen too).
The pool's speakers are split in halves many times: cap/threshold from one half, rates on the other half.
Reported: human false alarms and Qwen3-TTS misses on the measuring half (what the eval will look like if speakers shift).

  python exp3.py --cfg L1-8 L5-8 L1-8+L5-8 --C 1 0.1 --q 0.98 0.99 0.995
A config "A+B" averages the standardised scores of views A and B.  Prefix "w:" selects WavLM-large features.
"""
import argparse, csv, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_logo import LogReg, view

D = r"hellcat_data\t17v2\work\kdf_data"
F = r"hellcat_data\t17v2\feats"
X = r"hellcat_data\t17v2\x"
BB = {"": "wav2vec2-xls-r-300m", "w:": "wavlm-large"}
HELD = "qwen3_tts"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", nargs="+", default=["L1-8"])
    ap.add_argument("--C", type=float, nargs="+", default=[1.0])
    ap.add_argument("--q", type=float, nargs="+", default=[0.98, 0.99])
    ap.add_argument("--zx", action="store_true")
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--held", default=HELD)
    a = ap.parse_args()
    pr = {r["utt_id"]: r for r in csv.DictReader(open(os.path.join(D, "protocol.csv"), encoding="utf-8"))}
    Z = {}

    def get(spec):
        pre = "w:" if spec.startswith("w:") else ""
        v = spec[len(pre):]
        if (pre, "z") not in Z:
            Z[(pre, "z")] = {n: np.load(os.path.join(F, "%s_%s.npz" % (n, BB[pre])), allow_pickle=True) for n in ("train", "dev")}
        z = Z[(pre, "z")]
        return list(z["train"]["utt_id"]), view(z["train"], v, True), list(z["dev"]["utt_id"]), view(z["dev"], v, True)

    for cfg in a.cfg:
        for C in a.C:
            runs = []   # per seed: (pool rows, pool scores)
            for seed in (2026, 2027, 2028):
                tot = None
                for spec in cfg.split("+"):
                    tid, Ftr, did, Fdv = get(spec)
                    trow, drow = [pr[u] for u in tid], [pr[u] for u in did]
                    tsys, tspk = np.array([r["system"] for r in trow]), np.array([r["speaker"] for r in trow])
                    spk_all = sorted(set(tspk))
                    keep = set(np.random.default_rng(seed).choice(spk_all, int(round(0.8 * len(spk_all))), replace=False))
                    k = np.array([s in keep for s in tspk])
                    gens = sorted(set(tsys) - {"human"})
                    seen = [g for g in gens if g != a.held]
                    m = k & ((tsys == "human") | np.isin(tsys, seen))
                    clf = LogReg(C).fit(Ftr[m], (tsys[m] != "human").astype(np.float32))
                    dc0 = np.array([r["rendering"] == "c0" for r in drow])
                    rows = [r for r, kk in zip(trow, k) if not kk] + [r for r, c in zip(drow, dc0) if c]
                    s = np.r_[clf.score(Ftr[~k]), clf.score(Fdv[dc0])]
                    hm = np.array([r["system"] == "human" for r in rows])
                    s = (s - s[hm].mean()) / (s[hm].std() + 1e-9)
                    tot = s if tot is None else tot + s
                runs.append((rows, tot / len(cfg.split("+"))))
            for q in a.q:
                fa, miss, smiss = [], [], []
                for rows, s in runs:
                    spk = np.array([r["speaker"] for r in rows])
                    sysn = np.array([r["system"] for r in rows])
                    us = sorted(set(spk))
                    for t in range(a.splits):
                        half = set(np.random.default_rng(1000 + t).permutation(us)[: len(us) // 2])
                        A = np.array([x in half for x in spk])
                        cap = np.quantile(s[A & (sysn == "human")], q)
                        fa.append(100 * (s[~A & (sysn == "human")] >= cap).mean())
                        miss.append(100 * (s[~A & (sysn == a.held)] < cap).mean())
                        smiss.append(100 * (s[~A & (sysn != "human") & (sysn != a.held)] < cap).mean())
                print("%-22s C=%-5g q=%.3f | human FA %4.1f (p90 %4.1f) | %s miss %4.1f (p90 %4.1f) | seen-gen miss %4.2f | pool %d speakers" % (
                    cfg, C, q, np.mean(fa), np.percentile(fa, 90), a.held[:6], np.mean(miss), np.percentile(miss, 90), np.mean(smiss), len(set(r["speaker"] for r in runs[0][0]))), flush=True)


if __name__ == "__main__":
    main()
