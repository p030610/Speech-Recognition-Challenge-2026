"""Hellcat / KDF v2: frozen low-layer features + linear classifier, organizers' R1 rule on DEV halves, with options.

  --xreal SETS   add human clips of these extra sets (zx = more utterances of the Zeroth TRAIN speakers, libri, kss)
  --xfake SETS   add the codec / vocoder copies of these sets as generated
  --ood SETS     report how often human clips of these (unused) sets are flagged at the dev threshold
  --clip q       saturating score: cap at quantile q of the threshold half's human scores
"""
import argparse, csv, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_logo import LogReg, view
from logo import r1_dev

D = r"hellcat_data\t17v2\work\kdf_data"
F = r"hellcat_data\t17v2\feats"
X = r"hellcat_data\t17v2\x"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bb", default="wav2vec2-xls-r-300m")
    ap.add_argument("--train", default="trainnow")
    ap.add_argument("--seen", nargs="+", required=True)
    ap.add_argument("--views", nargs="+", default=["L5-8"])
    ap.add_argument("--std", action="store_true")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--clip", type=float, nargs="+", default=[0.99])
    ap.add_argument("--xreal", nargs="*", default=[])
    ap.add_argument("--xfake", nargs="*", default=[])
    ap.add_argument("--ood", nargs="*", default=["libri", "kss"])
    a = ap.parse_args()
    ztr = np.load(os.path.join(F, "%s_%s.npz" % (a.train, a.bb)), allow_pickle=True)
    zdv = np.load(os.path.join(F, "dev_%s.npz" % a.bb), allow_pickle=True)
    zx = np.load(os.path.join(F, "xall_%s.npz" % a.bb), allow_pickle=True)
    tr = {r["utt_id"]: r for r in csv.DictReader(open(os.path.join(X, a.train + ".csv"), encoding="utf-8"))}
    trows = [tr[u] for u in ztr["utt_id"]]
    xr = {r["utt_id"]: r for r in csv.DictReader(open(os.path.join(X, "xall.csv"), encoding="utf-8"))}
    xrows = [xr[u] for u in zx["utt_id"]]
    P = {r["utt_id"]: r for r in csv.DictReader(open(os.path.join(D, "protocol.csv"), encoding="utf-8")) if r["split"] == "dev"}
    drows = [P[u] for u in zdv["utt_id"]]
    gens = sorted({r["system"] for r in drows} - {"human"})
    held = [g for g in gens if g not in a.seen]
    tsys, tspk = np.array([r["system"] for r in trows]), np.array([r["speaker"] for r in trows])
    xset, xhum, xspk = np.array([r["set"] for r in xrows]), np.array([r["system"] == "human" for r in xrows]), np.array([r["speaker"] for r in xrows])
    spk_all = sorted(set(tspk))
    for v in a.views:
        Ftr, Fdv, Fx = view(ztr, v, a.std), view(zdv, v, a.std), view(zx, v, a.std)
        fits = []
        for seed in (2026, 2027, 2028):
            keep = set(np.random.default_rng(seed).choice(spk_all, int(round(0.8 * len(spk_all))), replace=False))
            m = np.array([s in keep for s in tspk]) & ((tsys == "human") | np.isin(tsys, a.seen))
            zk = np.array([(s in keep) or not s.isdigit() for s in xspk])        # Zeroth speakers follow the seed, other corpora are all used
            mr = xhum & np.isin(xset, a.xreal) & zk
            mf = ~xhum & np.isin(xset, a.xfake) & zk
            Xn = np.concatenate([Ftr[m], Fx[mr], Fx[mf]])
            y = np.r_[(tsys[m] != "human").astype(np.float32), np.zeros(mr.sum(), np.float32), np.ones(mf.sum(), np.float32)]
            clf = LogReg(a.C).fit(Xn, y)
            fits.append((seed, dict(zip(zdv["utt_id"], clf.score(Fdv))), {s: clf.score(Fx[xhum & (xset == s)]) for s in a.ood}))
        for q in a.clip:
            res, ood = [], {s: [] for s in a.ood}
            for seed, S, O in fits:
                r = r1_dev(drows, S, a.seen, held, seed, cap_q=q)
                res.append(r)
                for s in a.ood:
                    ood[s].append(100 * float((O[s] >= r["tau"]).mean()))
            f = lambda k: np.mean([r[k] for r in res])
            print("%-5s%s q=%.2f xreal=%s xfake=%s | humanFA %4.1f (vocos %5.1f bigvgan %5.1f mulaw %5.1f) %s | " % (
                v, "+std" if a.std else "", q, ",".join(a.xreal) or "-", ",".join(a.xfake) or "-", f("fa_human"), f("fa_human_vocos"), f("fa_human_bigvgan"), f("fa_human_mulaw"),
                " ".join("FA[%s] %5.1f" % (s, np.mean(ood[s])) for s in a.ood))
                + " ".join("%s%s miss %5.1f eer %4.1f" % ("*" if g in held else "", g[:8], f("miss_" + g), f("eer_" + g)) for g in gens if g in held), flush=True)


if __name__ == "__main__":
    main()
