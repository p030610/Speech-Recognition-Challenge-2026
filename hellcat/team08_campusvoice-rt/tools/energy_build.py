"""Per-window (512 samples) log power of every eval file, for the SNR-adaptive endpointer replay."""
import json, os, sys
import numpy as np, soundfile as sf
REPO = r"asr-challenge"; AUD = r"hellcat_data\t08_cv\eval"
out = {}
for l in open(os.path.join(REPO, "data/eval/manifest.jsonl"), encoding="utf-8"):
    m = json.loads(l)
    x, _ = sf.read(os.path.join(AUD, m["audio"]), dtype="float32")
    n = len(x) // 512
    p = (x[: n * 512].reshape(n, 512) ** 2).mean(1)
    out[m["id"]] = np.round(10 * np.log10(p + 1e-12), 2).tolist()
json.dump(out, open(r"hellcat_data\t08_cv\replay\energy.json", "w"))
print("ok", len(out))
