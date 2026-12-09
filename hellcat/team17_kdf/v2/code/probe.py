"""Hellcat / KDF v2: which frozen features separate an UNSEEN generator from human speech?  DEV ONLY.

Speakers of the dev grid are split in halves (3 seeds). A ridge classifier is fit on half A (human/c0 vs generators/c0)
and tested on half B.  "unseen": the target generator is left out of the fit.  "seen": it is included (upper bound).
Printed: EER of the target vs human on half B, and the miss rate at the threshold where 2 % of half-B humans are flagged.

  python probe.py <feats.npz> [target generator, default qwen3_tts]
"""
import csv, os, sys

import numpy as np

D = os.environ.get("KDF_DATA", r"hellcat_data\t17v2\work\kdf_data")


def eer(neg, pos):
    s = np.r_[neg, pos]
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))].astype(bool)
    ths = np.unique(s)
    far = np.array([(s[~y] >= t).mean() for t in ths])
    frr = np.array([(s[y] < t).mean() for t in ths])
    i = int(np.argmin(np.abs(far - frr)))
    return 100 * (far[i] + frr[i]) / 2


def ridge(X, y, lam=1.0):
    m, s = X.mean(0), X.std(0) + 1e-6
    Z = (X - m) / s
    K = Z @ Z.T                                   # dual form: few samples, many dimensions
    al = np.linalg.solve(K + lam * len(Z) * np.eye(len(Z)), y - y.mean())
    w = Z.T @ al
    return lambda Q: ((Q - m) / s) @ w


def main():
    z = np.load(sys.argv[1], allow_pickle=True)
    target = sys.argv[2] if len(sys.argv) > 2 else "qwen3_tts"
    P = {r["utt_id"]: r for r in csv.DictReader(open(os.path.join(D, "protocol.csv"), encoding="utf-8")) if r["split"] == "dev"}
    ids = list(z["utt_id"])
    rows = [P[u] for u in ids]
    mu, sd = z["mu"].astype(np.float32), z["sd"].astype(np.float32)
    c0 = np.array([r["rendering"] == "c0" for r in rows])
    sysn = np.array([r["system"] for r in rows])
    spk = np.array([r["speaker"] for r in rows])
    gens = sorted(set(sysn[c0]) - {"human"})
    L = mu.shape[1]
    views = [("L%02d mean" % l, mu[:, l]) for l in range(L)] + [("L%02d mean+std" % l, np.concatenate([mu[:, l], sd[:, l]], 1)) for l in range(0, L, 4)]
    views += [("avg mean", mu.mean(1)), ("avg mean+std", np.concatenate([mu.mean(1), sd.mean(1)], 1)),
              ("cat low L1-8 mean", mu[:, 1:9].reshape(len(mu), -1)), ("cat all mean", mu.reshape(len(mu), -1))]
    print("target %s | %d dev utterances | columns: unseen EER, unseen miss@2%%FA, seen EER, seen miss@2%%FA" % (target, c0.sum() // (len(gens) + 1)))
    for name, F in views:
        res = []
        for seed in (2026, 2027, 2028):
            us = sorted(set(spk))
            half = set(np.random.default_rng(seed).permutation(us)[: len(us) // 2])
            A = np.array([s in half for s in spk]) & c0
            B = np.array([s not in half for s in spk]) & c0
            hB, tB = B & (sysn == "human"), B & (sysn == target)
            out = []
            for seen in (False, True):
                tr = A & ((sysn != target) | seen)
                f = ridge(F[tr], (sysn[tr] != "human").astype(np.float32) * 2 - 1)
                h, t = f(F[hB]), f(F[tB])
                out += [eer(h, t), 100 * (t < np.quantile(h, 0.98)).mean()]
            res.append(out)
        r = np.mean(res, 0)
        print("%-22s unseen EER %5.1f miss %5.1f | seen EER %5.1f miss %5.1f" % (name, r[0], r[1], r[2], r[3]))


if __name__ == "__main__":
    main()
