"""Hellcat / KDF: score a split with one or more trained detectors (ensemble = mean of standardised logits).

Each model's logit is standardised with the mean/std of its own scores on DEV bona fide files (stored at training
time), so no Eval statistic is used. Only the audio is read: file names, generator names and labels are not inputs.

  python score_det.py --tags xlsr_logo_hifigan wavlm_logo_hifigan --split dev          # prints dev EER per generator
  python score_det.py --tags xlsr_all wavlm_all --split eval --out scores_hellcat.csv  # writes utt_id,score
"""
import argparse, json, os, sys
import numpy as np
import torch

ROOT = os.environ.get("KDF_ROOT", "/workspace/kdf")
sys.path.insert(0, os.path.join(ROOT, "kdf-challenge"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_csv, write_csv
from evaluation.metrics import eer
from train_det import Det, DATA, files, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--split", choices=["dev", "eval"], required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump", default=None)
    a = ap.parse_args()

    if a.split == "dev":
        gens = ["vocos"] + sorted(d for d in os.listdir(os.path.join(DATA, "ext")) if os.path.isdir(os.path.join(DATA, "ext", d)))
        sets = files("dev", gens)
        ids = None
    else:
        rows = [r for r in read_csv(os.path.join(DATA, "protocol.csv")) if r["split"] == "eval"]
        sets = {"eval": [os.path.join(DATA, r["path"].replace("\\", "/")) for r in rows]}
        ids = [r["utt_id"] for r in rows]

    Z = {}
    for tag in a.tags:
        d = os.path.join(ROOT, "runs", tag)
        S = json.load(open(os.path.join(d, "summary.json")))
        last = S["hist"][-1]
        model = Det(S["args"]["model"]).cuda()
        model.load_state_dict(torch.load(os.path.join(d, "model.pt"), map_location="cuda"))
        Z[tag] = {k: (score(model, v) - last["real_mean"]) / (last["real_std"] + 1e-9) for k, v in sets.items()}
        del model
        torch.cuda.empty_cache()
        print("scored with", tag, flush=True)

    ens = {k: np.mean([Z[t][k] for t in a.tags], 0) for k in sets}
    if a.dump:  # standardised ensemble scores per file list, for fusion with the spectral branch
        np.savez(a.dump, **({"ids": np.array(ids), "z": ens["eval"]} if a.split == "eval" else ens))
    if a.split == "dev":
        for name, sc in list(Z.items()) + [("ENSEMBLE", ens)]:
            res = {g: 100 * eer(np.r_[np.zeros(len(sc["real"])), np.ones(len(sc[g]))], np.r_[sc["real"], sc[g]])[0] for g in sc if g != "real"}
            print("=== dev EER%% %-22s " % name + "  ".join("%s %.2f" % kv for kv in res.items()) + " ===")
    else:
        out = a.out or os.path.join(ROOT, "scores_eval.csv")
        write_csv(out, [{"utt_id": i, "score": "%.6f" % s} for i, s in zip(ids, ens["eval"])], ["utt_id", "score"])
        print("=== wrote %d eval scores -> %s ===" % (len(ids), out))


if __name__ == "__main__":
    main()
