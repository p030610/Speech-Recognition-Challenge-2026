"""Hellcat / KDF: final score = standardised self-supervised ensemble score + standardised spectral-branch score.

Both terms are standardised with statistics of DEV bona fide files. The rule ("sum") and the spectral classifier
(gradient boosting on three long-term spectrum statistics) were chosen on dev with generators left out.

  python fuse.py /workspace/kdf/ssl_eval_z.npz /workspace/kdf/spec_eval_z.npz /workspace/kdf/scores_hellcat_v2.csv
"""
import os, sys
import numpy as np

ROOT = os.environ.get("KDF_ROOT", "/workspace/kdf")
sys.path.insert(0, os.path.join(ROOT, "kdf-challenge"))
from common import write_csv
from evaluation.metrics import eer

ssl_eval, spec_eval, out = sys.argv[1:4]
# dev: every generator here was seen in training, so this is only a sanity check of the fused score
sd, pd = dict(np.load(os.path.join(ROOT, "ssl_dev_z.npz"))), dict(np.load(os.path.join(ROOT, "spec_dev_z.npz")))
sr = sd["real"] + pd["real"]
res = {g: 100 * eer(np.r_[np.zeros(len(sr)), np.ones(len(sd[g]))], np.r_[sr, sd[g] + pd[g]])[0] for g in sd if g != "real"}
print("=== dev EER% of the fused score (all generators seen): " + "  ".join("%s %.2f" % kv for kv in res.items()) + " ===")

a, b = np.load(ssl_eval), np.load(spec_eval)
assert list(a["ids"]) == list(b["ids"])
z = a["z"] + b["z"]
write_csv(out, [{"utt_id": i, "score": "%.6f" % s} for i, s in zip(a["ids"], z)], ["utt_id", "score"])
print("=== wrote %d fused eval scores -> %s ===" % (len(z), out))
