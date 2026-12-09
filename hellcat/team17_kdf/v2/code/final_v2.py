"""Hellcat / KDF v2 (Track 1): leave-one-generator-out detector on frozen XLS-R low-layer features.

Per fold (all, without_<generator>) and seed (2026-2028, the draw of 80 % of the TRAIN speakers, as the organizers do):
  human    = challenge TRAIN human/c0 (+ --zx: more utterances of the same Zeroth TRAIN speakers)
  generated= challenge TRAIN c0 cells of the fold's SEEN generators only
  score    = logistic regression on layers --view (time mean + std), capped at quantile --q of the DEV human/c0 scores

  python final_v2.py dev   --q 0.99 0.98 0.97        # organizers' R1 rule on dev halves (their --split dev), no eval
  python final_v2.py final --q 0.98 --out results/hellcat   # writes scores_<fold>_s<seed>.csv for dev + eval + FLEURS rows
"""
import argparse, csv, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_logo import LogReg, view
from logo import r1_dev

WORK = r"hellcat_data\t17v2\work"
D = os.path.join(WORK, "kdf_data")
F = r"hellcat_data\t17v2\feats"
X = r"hellcat_data\t17v2\x"
SEEDS = (2026, 2027, 2028)


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def feats(name, bb, v, std):
    z = np.load(os.path.join(F, "%s_%s.npz" % (name, bb)), allow_pickle=True)
    return list(z["utt_id"]), view(z, v, std)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dev", "final"])
    ap.add_argument("--bb", default="wav2vec2-xls-r-300m")
    ap.add_argument("--view", default="L1-8")
    ap.add_argument("--nostd", action="store_true")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--q", type=float, nargs="+", default=[0.98])
    ap.add_argument("--zx", action="store_true")
    ap.add_argument("--folds", nargs="*", default=None)
    ap.add_argument("--out", default="results/hellcat")
    a = ap.parse_args()
    std = not a.nostd
    P = rd(os.path.join(D, "protocol.csv"))
    pr = {r["utt_id"]: r for r in P}
    tid, Ftr = feats("train", a.bb, a.view, std)
    trow = [pr[u] for u in tid]
    assert all(r["split"] == "train" and r["rendering"] == "c0" for r in trow)
    tsys, tspk = np.array([r["system"] for r in trow]), np.array([r["speaker"] for r in trow])
    gens = sorted(set(tsys) - {"human"})
    spk_all = sorted(set(tspk))
    did, Fdv = feats("dev", a.bb, a.view, std)
    drows = [pr[u] for u in did]
    assert gens == sorted({r["system"] for r in drows} - {"human"})
    if a.zx:
        xr = {r["utt_id"]: r for r in rd(os.path.join(X, "xall.csv"))}
        xid, Fx = feats("xall", a.bb, a.view, std)
        mzx = np.array([xr[u]["set"] == "zx" and xr[u]["system"] == "human" for u in xid])
        Fzx, zspk = Fx[mzx], np.array([xr[u]["speaker"] for u in xid])[mzx]
        assert set(zspk) <= set(spk_all)
    if a.mode == "final":
        eid, Fev = feats("eval", a.bb, a.view, std)
        fid, Ffl = feats("fleurs", a.bb, a.view, std)
        os.makedirs(os.path.join(WORK, a.out), exist_ok=True)
    folds = {"all": gens, **{"without_" + g: [x for x in gens if x != g] for g in gens}}
    S = {}
    for name, seen in folds.items():
        if a.folds and name not in a.folds:
            continue
        for seed in SEEDS:
            keep = set(np.random.default_rng(seed).choice(spk_all, int(round(0.8 * len(spk_all))), replace=False))
            k = np.array([s in keep for s in tspk])
            neg, pos = k & (tsys == "human"), k & np.isin(tsys, seen)
            Xn, y = [Ftr[neg], Ftr[pos]], [np.zeros(neg.sum(), np.float32), np.ones(pos.sum(), np.float32)]
            if a.zx:
                kz = np.array([s in keep for s in zspk])
                Xn.append(Fzx[kz])
                y.append(np.zeros(kz.sum(), np.float32))
            clf = LogReg(a.C).fit(np.concatenate(Xn), np.concatenate(y))
            sd = clf.score(Fdv)
            S[(name, seed)] = dict(zip(did, sd))
            if a.mode == "final":
                h = np.array([v for v, r in zip(sd, drows) if r["system"] == "human" and r["rendering"] == "c0"])
                cap = float(np.quantile(h, a.q[0]))
                ids = did + eid + fid
                sc = np.minimum(np.r_[sd, clf.score(Fev), clf.score(Ffl)], cap)
                with open(os.path.join(WORK, a.out, "scores_%s_s%d.csv" % (name, seed)), "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["utt_id", "score"])
                    w.writerows([u, "%.6f" % v] for u, v in zip(ids, sc))
                print("wrote %s seed %d: %d scores, cap %.3f, train human %d generated %d" % (name, seed, len(ids), cap, len(np.concatenate(y)) - int(pos.sum()), int(pos.sum())), flush=True)
    if a.mode == "dev":
        for q in a.q:
            worst, line = [], []
            for g in gens:
                if ("without_" + g, SEEDS[0]) not in S:
                    continue
                seen = [x for x in gens if x != g]
                rs = [r1_dev(drows, S[("without_" + g, s)], seen, [g], s, cap_q=q) for s in SEEDS]
                m = np.mean([r["miss_" + g] for r in rs])
                worst.append(m)
                line.append("%s %.1f [%.1f-%.1f] (FA %.1f, seen-miss max %.1f)" % (g[:9], m, min(r["miss_" + g] for r in rs), max(r["miss_" + g] for r in rs),
                            np.mean([r["fa_human"] for r in rs]), max(np.mean([r["miss_" + x] for r in rs]) for x in seen)))
            extra = ""
            if ("all", SEEDS[0]) in S:
                rs = [r1_dev(drows, S[("all", s)], gens, [], s, cap_q=q) for s in SEEDS]
                extra = " | all-seen: FA %.1f, miss max %.1f" % (np.mean([r["fa_human"] for r in rs]), max(np.mean([r["miss_" + x] for r in rs]) for x in gens))
            print("view %s%s zx=%s q=%.2f | held-out miss: %s | WORST %.1f MEAN %.1f%s" % (a.view, "+std" if std else "", a.zx, q, "; ".join(line), max(worst), np.mean(worst), extra), flush=True)


if __name__ == "__main__":
    main()
