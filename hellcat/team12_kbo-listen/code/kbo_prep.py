"""Hellcat / KBO-Listen: cut every clip at its query times and build training targets.

Chunk k of a clip = audio in (t[k-1], t[k]]  (t = query times; chunk 0 starts at 0 s). A query is always placed in the
pause after an utterance, so a chunk holds whole utterances and the answer at t[k] needs only chunks 0..k.
Train target = the chunk's transcript with an action code after every utterance that changes the game state:
  [B] ball  [S] strike  [F] foul  [W] walk  [P0]-[P3] ball in play with that many outs
  [Cbs] count mention  [Oo] outs mention  [NB] new batter
Codes come from the organizers' labelling (kbolisten/events.py) applied to the train scripts and game records.
Dev and test get audio chunks only.

  python kbo_prep.py            # all splits
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import soundfile as sf
import soxr

ROOT = os.environ.get("KBO_ROOT", "/workspace/kbo")
sys.path.insert(0, os.path.join(ROOT, "kbo-listen"))
from kbolisten import events as EV

DS = os.path.join(ROOT, "kbo-listen", "dataset")
OUT = os.path.join(ROOT, "chunks")
SIMPLE = {"ball": "[B]", "strike": "[S]", "foul": "[F]", "walk": "[W]"}


def codes(label, text):
    out = ""
    for name, kw in EV.to_actions(label, text):
        if name in SIMPLE:
            out += SIMPLE[name]
        elif name == "in_play":
            out += "[P%d]" % kw["outs"]
        elif name == "set_count":
            out += "[C%d%d]" % (kw["b"], kw["s"])
        elif name == "set_outs":
            out += "[O%d]" % kw["o"]
        elif name == "new_batter":
            out += "[NB]"
    return out


def cut(job):
    split, cid, times = job
    x, sr = sf.read(os.path.join(DS, split, "audio", cid + ".wav"), dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    d = os.path.join(OUT, split, cid)
    os.makedirs(d, exist_ok=True)
    prev, durs = 0.0, []
    for k, t in enumerate(times):
        seg = x[int(prev * sr):int(t * sr)]
        seg = soxr.resample(seg, sr, 16000) if sr != 16000 else seg
        sf.write(os.path.join(d, "%03d.wav" % k), seg, 16000, subtype="PCM_16")
        durs.append(len(seg) / 16000)
        prev = t
    return cid, durs


def main():
    events = {}
    lab = os.path.join(ROOT, "labels_train_dev.jsonl")
    for line in open(lab, encoding="utf-8"):
        r = json.loads(line)
        events[r["clip_id"]] = r["events"]
    for split in ("train", "dev", "test"):
        queries = json.load(open(os.path.join(DS, split, "queries.json")))
        jobs = [(split, cid, sorted(ts)) for cid, ts in queries.items()]
        with ProcessPoolExecutor(48) as ex:
            durs = dict(ex.map(cut, jobs, chunksize=4))
        text = {}
        if split == "train":
            for line in open(os.path.join(DS, "train", "scripts.jsonl"), encoding="utf-8"):
                s = json.loads(line)
                exs = EV.examples(s["utts"], events[s["clip_id"]])
                ts, prev, out = sorted(queries[s["clip_id"]]), 0.0, []
                for t in ts:
                    parts = []
                    for x in exs:
                        if prev < x["end"] <= t:
                            c = codes(x["label"], x["text"]) if x["label"] != "none" else ""
                            parts.append(x["text"] + (" " + c if c else ""))
                    out.append(" ".join(parts))
                    prev = t
                text[s["clip_id"]] = out
        rows = []
        for cid, ts in queries.items():
            for k, t in enumerate(sorted(ts)):
                r = {"clip": cid, "k": k, "t": t, "dur": round(durs[cid][k], 3), "path": os.path.join(OUT, split, cid, "%03d.wav" % k)}
                if split == "train":
                    r["text"] = text[cid][k]
                rows.append(r)
        json.dump(rows, open(os.path.join(OUT, split + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
        d = np.array([r["dur"] for r in rows])
        print("=== %s: %d clips, %d chunks, %.1f h, chunk seconds mean %.1f p95 %.1f max %.1f%s ===" % (
            split, len(queries), len(rows), d.sum() / 3600, d.mean(), np.percentile(d, 95), d.max(),
            " | empty targets %d" % sum(not r["text"] for r in rows) if split == "train" else ""), flush=True)
        if split == "train":
            for r in rows[:4]:
                print("   ", r["dur"], "|", r["text"])


if __name__ == "__main__":
    main()
