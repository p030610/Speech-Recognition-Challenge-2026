"""Hellcat / KDF v2: put the organizers' PUBLISHED eval generated speech (kdf_eval_v2, c0 cells) into my data directory
and add the rows to protocol.csv, so their scoring script (v2/scripts/run_logo.py --split eval) can run on my scores.

c0 cells      : the published FLAC, copied sample for sample.
other cells   : mulaw / vocos / bigvgan of generated speech are needed only so that the score files cover every utt_id.
                The published files are already cropped, so these are rendered from the 4 s crop (theirs were rendered
                from the full utterance). No leaderboard number uses these cells.
Nothing is scored here.
"""
import csv, os, sys

import numpy as np
import soundfile as sf

WORK = r"hellcat_data\t17v2\work"
sys.path.insert(0, WORK)
sys.path.insert(0, os.path.join(WORK, "data"))
from common import PROTOCOL_FIELDS, align_to, file_stats, read_csv, save_wav, standardize, write_csv  # noqa: E402
from render import RENDERERS  # noqa: E402

UP = r"kdf-challenge\v2\kdf_eval_v2"
D = os.path.join(WORK, "kdf_data")
ev = [r for r in read_csv(os.path.join(UP, "protocol_eval.csv")) if r["corpus"] == "zeroth" and r["label"] == "generated"]
runs = {rd: RENDERERS[rd]("cuda") for rd in ["mulaw", "vocos", "bigvgan"]}
rows = []
for i, r in enumerate(ev):
    x, sr = sf.read(os.path.join(UP, r["path"]), dtype="float32")
    assert sr == 16000 and len(x) == 64600
    cells = [("c0", x)]
    for rd, run in runs.items():
        y, _ = align_to(np.asarray(run(x), np.float32), x)
        cells.append((rd, standardize(y, 0)))
    for rd, y in cells:
        cid = "%s__%s__%s" % (r["system"], rd, r["source_utt"])
        rel = "proc/%s/%s/eval/%s.wav" % (r["system"], rd, cid)
        save_wav(os.path.join(D, rel), y)
        rows.append({"utt_id": cid, "path": rel, "split": "eval", "source": "generated", "system": r["system"], "rendering": rd,
                     "speaker": r["speaker"], "source_utt": r["source_utt"], "corr_src": "nan", "lsd_src": "nan", **file_stats(y)})
    if i % 300 == 0:
        print(i, len(ev), flush=True)
P = read_csv(os.path.join(D, "protocol.csv"))
keep_ids = {r["source_utt"] for r in ev}
P = [p for p in P if not (p["split"] == "eval" and (p["system"] != "human" or p["source_utt"] not in keep_ids))]
write_csv(os.path.join(D, "protocol.csv"), P + rows, PROTOCOL_FIELDS)
from collections import Counter
print(Counter((p["split"], p["system"] == "human") for p in P + rows))
tid = {r["utt_id"] for r in read_csv(os.path.join(WORK, "results", "scores_logo_all_s2026_eval.csv"))}
mine = {p["utt_id"] for p in P + rows if p["split"] in ("dev", "eval")} | {r["utt_id"] for r in read_csv(os.path.join(D, "protocol_fleurs.csv"))}
print("their score ids", len(tid), "| mine (dev + eval + fleurs)", len(mine), "| identical:", tid == mine)
