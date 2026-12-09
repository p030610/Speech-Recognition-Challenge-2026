"""Hellcat / KDF v2: how does a detector score the DEV grid (protocol.csv, split == dev)?  Dev only, never eval.

Prints, per (system, rendering) cell: mean score, EER against human/c0, and the share above the human/c0 99 % point.

  python diag_dev.py <model name> <weights.pt> [<model name> <weights.pt> ...]     # several = mean of standardised logits
"""
import csv, os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from det import Det, score

D = os.environ.get("KDF_DATA", r"hellcat_data\t17v2\work\kdf_data")


def eer(neg, pos):
    s = np.r_[neg, pos]
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))].astype(bool)
    ths = np.unique(s)
    far = np.array([(s[~y] >= t).mean() for t in ths])
    frr = np.array([(s[y] < t).mean() for t in ths])
    i = int(np.argmin(np.abs(far - frr)))
    return 100 * (far[i] + frr[i]) / 2


def main():
    rows = [r for r in csv.DictReader(open(os.path.join(D, "protocol.csv"), encoding="utf-8")) if r["split"] == "dev"]
    paths = [os.path.join(D, r["path"]) for r in rows]
    zs = []
    for name, w in zip(sys.argv[1::2], sys.argv[2::2]):
        m = Det(name).cuda()
        print("load", w, m.load_state_dict(torch.load(w, map_location="cuda"), strict=False), flush=True)
        s = score(m, paths)
        h = np.array([v for v, r in zip(s, rows) if r["system"] == "human" and r["rendering"] == "c0"])
        zs.append((s - h.mean()) / (h.std() + 1e-9))
        del m
        torch.cuda.empty_cache()
    z = np.mean(zs, 0)
    cell = {}
    for v, r in zip(z, rows):
        cell.setdefault((r["system"], r["rendering"]), []).append(v)
    h = np.array(cell[("human", "c0")])
    tau = np.quantile(h, 0.99)
    print("cells %d | human/c0 n=%d | threshold = human/c0 99%% point %.2f" % (len(cell), len(h), tau))
    for k in sorted(cell):
        v = np.array(cell[k])
        print("%-14s %-15s n=%4d  mean %7.2f  p5 %7.2f  EER vs human/c0 %5.1f%%  above threshold %5.1f%%" % (
            k[0], k[1], len(v), v.mean(), np.percentile(v, 5), eer(h, v) if k != ("human", "c0") else 0.0, 100 * (v >= tau).mean()))


if __name__ == "__main__":
    main()
