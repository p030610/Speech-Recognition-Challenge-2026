"""Hellcat / KDF version 3: score Eval once with the self-supervised ensemble, with or without the spectral branch.

Whether the spectral branch is added is decided here, before any Eval file is read, from the unseen-corpus check set
(ood_ko: FLEURS ko_kr validation+test and its resynthesised copies): the variant with the lower mean EER there is used.
Scores are standardised with DEV bona fide statistics. Eval: audio only (no labels, no file-name information).

  python final3.py wavlm_v3 xlsr_v3
"""
import os, sys, json
import numpy as np
import torch

ROOT = os.environ.get("KDF_ROOT", "/workspace/kdf")
sys.path.insert(0, os.path.join(ROOT, "kdf-challenge"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_csv, write_csv
from train_det import Det, score, files, xfiles, all_gens, E, DATA
import spec_branch as sb

tags = sys.argv[1:]
gens = all_gens()
SUB = 200

# ---- file lists (ood check set first; eval list is only a list of paths)
dev = files("dev", gens)
oreal, ofake = xfiles("ood_ko", gens)
oreal = oreal[:2 * SUB]
ofake = {g: [f for f, _ in v[:SUB]] for g, v in ofake.items()}
rows = [r for r in read_csv(os.path.join(DATA, "protocol.csv")) if r["split"] == "eval"]
eval_paths = [os.path.join(DATA, r["path"].replace("\\", "/")) for r in rows]

# ---- self-supervised ensemble, standardised per model with its dev bona fide scores
ssl = {"dev_real": 0, "ood_real": 0, "eval": 0, **{"ood/" + g: 0 for g in ofake}}
for tag in tags:
    S = json.load(open(os.path.join(ROOT, "runs", tag, "summary.json")))
    m = Det(S["args"]["model"]).cuda()
    m.load_state_dict(torch.load(os.path.join(ROOT, "runs", tag, "model.pt"), map_location="cuda"))
    sr = score(m, dev["real"])
    z = lambda ps: (score(m, ps) - sr.mean()) / (sr.std() + 1e-9)
    ssl["dev_real"] = ssl["dev_real"] + (sr - sr.mean()) / (sr.std() + 1e-9) / len(tags)
    ssl["ood_real"] = ssl["ood_real"] + z(oreal) / len(tags)
    for g in ofake:
        ssl["ood/" + g] = ssl["ood/" + g] + z(ofake[g]) / len(tags)
    ssl["eval"] = ssl["eval"] + z(eval_paths) / len(tags)
    del m
    torch.cuda.empty_cache()
    print("scored with", tag, flush=True)

# ---- spectral branch (gradient boosting on three long-term spectrum statistics, KDF train, all generators)
Z = sb.load_feats()
_, f = sb.fit(Z, gens, "gb", sb.COLS["all3"])
sd = f(Z["dev/real"])
zs = lambda X: (f(X) - sd.mean()) / (sd.std() + 1e-9)
spec = {"ood_real": zs(sb.feats(oreal)), **{"ood/" + g: zs(sb.feats(ofake[g])) for g in ofake}}

res = {}
for name, fn in (("ssl", lambda a, b: a), ("ssl+spec", lambda a, b: a + b)):
    sr = fn(ssl["ood_real"], spec["ood_real"])
    per = {g: E(sr[:SUB], fn(ssl["ood/" + g], spec["ood/" + g])) for g in ofake}
    res[name] = (float(np.mean(list(per.values()))), per)
    print("=== check set EER%% %-9s mean %.2f | %s ===" % (name, res[name][0], "  ".join("%s %.2f" % kv for kv in per.items())), flush=True)
choice = min(res, key=lambda k: res[k][0])
print("=== chosen on the check set: %s ===" % choice, flush=True)

final = ssl["eval"] if choice == "ssl" else ssl["eval"] + zs(sb.feats(eval_paths))
out = os.path.join(ROOT, "scores_hellcat_v3.csv")
write_csv(out, [{"utt_id": r["utt_id"], "score": "%.6f" % s} for r, s in zip(rows, final)], ["utt_id", "score"])
json.dump({"tags": tags, "choice": choice, "check_set_eer": {k: v[0] for k, v in res.items()}}, open(os.path.join(ROOT, "final3.json"), "w"), indent=1)
print("=== wrote %d eval scores -> %s ===" % (len(final), out))
