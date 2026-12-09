"""Hellcat / KDF v2: frozen low-layer features + linear classifier, scored with the organizers' R1 rule on DEV halves.

Fit on TRAIN cells (human vs the listed seen generators, 80 % of the train speakers per seed), threshold on half of the
dev speakers, rates on the other half.  Generators not in --seen are reported as held out.

  python exp_logo.py --train trainnow --seen knnvc openvoice_v2 mms_tts_kor --views L6 L5-8 L1-8 avg
"""
import argparse, csv, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from logo import r1_dev

D = r"hellcat_data\t17v2\work\kdf_data"
F = r"hellcat_data\t17v2\feats"
X = r"hellcat_data\t17v2\x"


def view(z, spec, std):
    mu, sd = z["mu"].astype(np.float32), z["sd"].astype(np.float32)
    if spec == "avg":
        ls = list(range(mu.shape[1]))
        a = [mu.mean(1)] + ([sd.mean(1)] if std else [])
        return np.concatenate(a, 1)
    lo, hi = (spec[1:].split("-") + [None])[:2]
    ls = list(range(int(lo), int(hi or lo) + 1))
    a = [mu[:, l] for l in ls] + ([sd[:, l] for l in ls] if std else [])
    return np.concatenate(a, 1)


class LogReg:
    """Standardise + L2 logistic regression (same recipe as the organizers' B1 head), full-batch L-BFGS on the GPU."""

    def __init__(self, C=1.0):
        self.C = C

    def fit(self, Xn, y):
        Xt = torch.tensor(Xn, device="cuda")
        self.m, self.s = Xt.mean(0), Xt.std(0) + 1e-6
        Z = (Xt - self.m) / self.s
        yt = torch.tensor(y, device="cuda", dtype=torch.float32)
        w = torch.zeros(Z.shape[1], device="cuda", requires_grad=True)
        b = torch.zeros(1, device="cuda", requires_grad=True)
        pw = (len(y) - y.sum()) / max(1.0, y.sum())
        opt = torch.optim.LBFGS([w, b], max_iter=300, tolerance_grad=1e-6, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            l = torch.nn.functional.binary_cross_entropy_with_logits(Z @ w + b, yt, pos_weight=torch.tensor(pw, device="cuda")) + (w ** 2).sum() / (2 * self.C * len(y))
            l.backward()
            return l
        opt.step(closure)
        self.w, self.b = w.detach().clone(), b.detach().clone()
        del Xt, Z, yt, opt
        torch.cuda.empty_cache()
        return self

    def score(self, Xn):
        out = [(((torch.tensor(Xn[i:i + 4096], device="cuda") - self.m) / self.s) @ self.w + self.b).cpu().numpy() for i in range(0, len(Xn), 4096)]
        return np.concatenate(out) if out else np.zeros(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bb", default="wav2vec2-xls-r-300m")
    ap.add_argument("--train", default="trainnow")
    ap.add_argument("--seen", nargs="+", required=True)
    ap.add_argument("--views", nargs="+", default=["L6", "L5-8", "L1-8", "avg"])
    ap.add_argument("--std", action="store_true")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--clip", type=float, default=0.0, help="cap scores at this quantile of the threshold-half human scores (0 = off)")
    a = ap.parse_args()
    ztr = np.load(os.path.join(F, "%s_%s.npz" % (a.train, a.bb)), allow_pickle=True)
    zdv = np.load(os.path.join(F, "dev_%s.npz" % a.bb), allow_pickle=True)
    tr = {r["utt_id"]: r for r in csv.DictReader(open(os.path.join(X, a.train + ".csv"), encoding="utf-8"))}
    trows = [tr[u] for u in ztr["utt_id"]]
    P = {r["utt_id"]: r for r in csv.DictReader(open(os.path.join(D, "protocol.csv"), encoding="utf-8")) if r["split"] == "dev"}
    drows = [P[u] for u in zdv["utt_id"]]
    gens = sorted({r["system"] for r in drows} - {"human"})
    held = [g for g in gens if g not in a.seen]
    tsys, tspk = np.array([r["system"] for r in trows]), np.array([r["speaker"] for r in trows])
    spk_all = sorted(set(tspk))
    for v in a.views:
        Ftr, Fdv = view(ztr, v, a.std), view(zdv, v, a.std)
        res = []
        for seed in (2026, 2027, 2028):
            keep = set(np.random.default_rng(seed).choice(spk_all, int(round(0.8 * len(spk_all))), replace=False))
            m = np.array([s in keep for s in tspk]) & ((tsys == "human") | np.isin(tsys, a.seen))
            clf = LogReg(a.C).fit(Ftr[m], (tsys[m] != "human").astype(np.float32))
            s = clf.score(Fdv)
            res.append(r1_dev(drows, dict(zip(zdv["utt_id"], s)), a.seen, held, seed, cap_q=a.clip))
        f = lambda k: np.mean([r[k] for r in res])
        print("%-6s%s | humanFA %4.1f (vocos %5.1f bigvgan %5.1f mulaw %5.1f) | " % (v, "+std" if a.std else "", f("fa_human"), f("fa_human_vocos"), f("fa_human_bigvgan"), f("fa_human_mulaw"))
              + " ".join("%s%s miss %5.1f eer %4.1f" % ("*" if g in held else "", g[:8], f("miss_" + g), f("eer_" + g)) for g in gens), flush=True)


if __name__ == "__main__":
    main()
