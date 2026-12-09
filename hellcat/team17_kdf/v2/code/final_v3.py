"""Hellcat / KDF v2 (Track 1), second configuration: three frozen low-layer views, averaged, with a stricter cap that is
set on more speakers.

Per fold (all, without_<generator>) and seed (2026-2028; the organizers' draw of 80 % of the TRAIN speakers):
  views    = XLS-R 300M layers 1-8, XLS-R 300M layers 5-8, WavLM-large layers 2-5 (time mean + std per layer)
  per view : standardise + L2 logistic regression (C=1); human = TRAIN human/c0 of the drawn speakers,
             generated = TRAIN c0 cells of the fold's SEEN generators of the drawn speakers
  calibration pool = human/c0 of DEV (20 speakers) + human/c0 of the TRAIN speakers NOT drawn for this seed (11 speakers)
  score    = mean over views of (view score standardised on the pool), capped at the --q quantile of the pool

  python final_v3.py --q 0.995 --out results/hellcat2
"""
import argparse, csv, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_logo import LogReg, view
from logo import r1_dev

WORK = r"hellcat_data\t17v2\work"
D = os.path.join(WORK, "kdf_data")
F = r"hellcat_data\t17v2\feats"
VIEWS = [("wav2vec2-xls-r-300m", "L1-8"), ("wav2vec2-xls-r-300m", "L5-8"), ("wavlm-large", "L2-5")]
SEEDS = (2026, 2027, 2028)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", type=float, default=0.995)
    ap.add_argument("--out", default="results/hellcat2")
    ap.add_argument("--dev_only", action="store_true", help="print the dev-halves check and write nothing")
    a = ap.parse_args()
    pr = {r["utt_id"]: r for r in csv.DictReader(open(os.path.join(D, "protocol.csv"), encoding="utf-8"))}
    Z = {}
    for bb in {b for b, _ in VIEWS}:
        Z[bb] = {n: np.load(os.path.join(F, "%s_%s.npz" % (n, bb)), allow_pickle=True) for n in (["train", "dev"] if a.dev_only else ["train", "dev", "eval", "fleurs"])}
    names = ["train", "dev"] + ([] if a.dev_only else ["eval", "fleurs"])
    ids = {n: list(Z[VIEWS[0][0]][n]["utt_id"]) for n in names}
    for bb in Z:
        assert all(list(Z[bb][n]["utt_id"]) == ids[n] for n in names)
    trow, drow = [pr[u] for u in ids["train"]], [pr[u] for u in ids["dev"]]
    tsys, tspk = np.array([r["system"] for r in trow]), np.array([r["speaker"] for r in trow])
    gens, spk_all = sorted(set(tsys) - {"human"}), sorted(set(tspk))
    dh = np.array([r["system"] == "human" and r["rendering"] == "c0" for r in drow])
    folds = {"all": gens, **{"without_" + g: [x for x in gens if x != g] for g in gens}}
    if not a.dev_only:
        os.makedirs(os.path.join(WORK, a.out), exist_ok=True)
    S = {}
    for name, seen in folds.items():
        for seed in SEEDS:
            keep = set(np.random.default_rng(seed).choice(spk_all, int(round(0.8 * len(spk_all))), replace=False))
            k = np.array([s in keep for s in tspk])
            m = k & ((tsys == "human") | np.isin(tsys, seen))
            pool_tr = ~k & (tsys == "human")
            tot = {n: 0.0 for n in names}
            pool = 0.0
            for bb, v in VIEWS:
                Fv = {n: view(Z[bb][n], v, True) for n in names}
                clf = LogReg(1.0).fit(Fv["train"][m], (tsys[m] != "human").astype(np.float32))
                sc = {n: clf.score(Fv[n]) for n in names}
                p = np.r_[sc["train"][pool_tr], sc["dev"][dh]]
                mu, sd = p.mean(), p.std() + 1e-9
                for n in names:
                    tot[n] = tot[n] + (sc[n] - mu) / sd / len(VIEWS)
                pool = pool + (p - mu) / sd / len(VIEWS)
            cap = float(np.quantile(pool, a.q))
            S[(name, seed)] = dict(zip(ids["dev"], np.minimum(tot["dev"], cap)))
            if not a.dev_only:
                allid = ids["dev"] + ids["eval"] + ids["fleurs"]
                sc = np.minimum(np.r_[tot["dev"], tot["eval"], tot["fleurs"]], cap)
                with open(os.path.join(WORK, a.out, "scores_%s_s%d.csv" % (name, seed)), "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["utt_id", "score"])
                    w.writerows([u, "%.6f" % x] for u, x in zip(allid, sc))
            print("%s seed %d: cap %.3f on %d pool humans (%d dev + %d left-out train), dev humans at the cap %d" % (
                name, seed, cap, len(pool), int(dh.sum()), int(pool_tr.sum()), int((tot["dev"][dh] >= cap).sum())), flush=True)
    # sanity print on dev halves with the organizers' R1 rule (the cap above already saw all dev humans, so this is optimistic)
    worst = []
    for g in gens:
        seen = [x for x in gens if x != g]
        rs = [r1_dev(drow, S[("without_" + g, s)], seen, [g], s) for s in SEEDS]
        worst.append(np.mean([r["miss_" + g] for r in rs]))
        print("  dev check, held out %-13s miss %4.1f | human FA %4.1f" % (g, worst[-1], np.mean([r["fa_human"] for r in rs])))
    print("  dev check: worst %.1f mean %.1f" % (max(worst), np.mean(worst)))


if __name__ == "__main__":
    main()
