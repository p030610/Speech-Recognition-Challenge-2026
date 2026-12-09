"""Hellcat / KDF v2: quick TRAIN cells for experiments while generation is still running.

Same processing as v2/data/build_protocol.py (crop_start + standardize), written for the systems given on the command
line only; an utterance is kept when every listed system fills the crop.  The final runs use build_protocol.py itself.

  python mk_train_now.py knnvc openvoice_v2 mms_tts_kor     -> x/trainnow/<system>/<utt>.wav and x/trainnow.csv
"""
import csv, os, sys

WORK = r"hellcat_data\t17v2\work"
sys.path.insert(0, WORK)
from common import crop_start, load_wav, read_csv, save_wav, speech_bounds, standardize  # noqa: E402

D, X = os.path.join(WORK, "kdf_data"), r"hellcat_data\t17v2\x"
systems = sys.argv[1:]
man = [r for r in read_csv(os.path.join(D, "manifest.csv")) if r["role"] == "sample" and r["split"] == "train"]
rows, drop = [], 0
for r in man:
    uid = r["utt_id"]
    cells = [("human", load_wav(os.path.join(D, r["path"])), (int(r["b_start"]), int(r["b_end"])))]
    ok = True
    for s in systems:
        p = os.path.join(D, "gen", s, "train", uid + ".wav")
        if not os.path.exists(p):
            ok = False
            break
        cells.append((s, load_wav(p), None))
    starts = [crop_start(uid, b or speech_bounds(x), 2026) for _, x, b in cells] if ok else [None]
    if not ok or any(st is None for st in starts):
        drop += 1
        continue
    for (s, x, _), st in zip(cells, starts):
        p = os.path.join(X, "trainnow", s, uid + ".wav")
        if not os.path.exists(p):
            save_wav(p, standardize(x, st))
        rows.append({"utt_id": "%s__c0__%s" % (s, uid), "path": p, "system": s, "speaker": r["speaker"], "source_utt": uid})
w = csv.DictWriter(open(os.path.join(X, "trainnow.csv"), "w", newline="", encoding="utf-8"), fieldnames=list(rows[0]))
w.writeheader()
w.writerows(rows)
print("kept %d utterances x %d cells, dropped %d" % (len(rows) // (len(systems) + 1), len(systems) + 1, drop))
