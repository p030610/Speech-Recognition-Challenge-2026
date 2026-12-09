"""Hellcat / Myanmar ASR + S2TT: unpack the organizers' parquet files into 16 kHz wav + jsonl manifests.

train split -> my_train.jsonl (all but the held-out rows) and my_val.jsonl (300 held-out rows, stratified by source)
test split  -> my_test.jsonl  (audio + Myanmar transcription + English and Korean reference translations)
The English / Korean files are row-aligned with the Myanmar file (their audio was re-encoded, so only the Myanmar audio is kept).
"""
import glob, io, json, os, random

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

D = r"hellcat_data\t_mm\drive"
OUT = r"hellcat_data\t_mm\data"


def rows(pat, cols):
    out = []
    for f in sorted(glob.glob(os.path.join(D, pat))):
        out += pq.read_table(f, columns=cols).to_pylist()
    return out


def wav(b):
    x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    if sr != 16000:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
    return x


def dur_of(b):
    i = sf.info(io.BytesIO(b))
    return i.frames / i.samplerate


def main():
    os.makedirs(os.path.join(OUT, "audio"), exist_ok=True)
    for split in ("train", "test"):
        pm = "train-0000?-of-00005.parquet" if split == "train" else "test-00000-of-00001.parquet"
        my = rows(pm, ["audio", "transcription", "source"])
        en = rows(pm.replace(".parquet", "-english.parquet"), ["audio", "transcription", "source"])
        ko = rows(pm.replace(".parquet", "-korean.parquet"), ["audio", "transcription", "source"])
        # the three files are row-aligned (checked: same source per row for my/en; the Korean file labels every row "fleurs")
        assert len(my) == len(en) == len(ko) and all(x["source"] == y["source"] for x, y in zip(my, en))
        out, unmatched = [], 0
        for i, r in enumerate(my):
            uid = "%s_%05d" % (split, i)
            p = os.path.join(OUT, "audio", uid + ".wav")
            x = wav(r["audio"]["bytes"])
            if not os.path.exists(p):
                sf.write(p, x, 16000, subtype="PCM_16")
            out.append({"id": uid, "source": r["source"], "audio": p, "dur": round(len(x) / 16000, 2), "my": r["transcription"],
                        "en": en[i]["transcription"], "ko": ko[i]["transcription"]})
        print("%s: %d rows" % (split, len(out)), flush=True)
        if split == "test":
            json.dump(out, open(os.path.join(OUT, "my_test.json"), "w", encoding="utf-8"), ensure_ascii=False)
        else:
            rng = random.Random(2026)
            by = {}
            for r in out:
                by.setdefault(r["source"], []).append(r)
            val = []
            for s, n in (("fleurs", 150), ("openslr", 75), ("mig-burmese-audio-transcription", 75)):
                val += rng.sample(by[s], n)
            vids = {r["id"] for r in val}
            # FLEURS: keep val sentences out of training even when spoken by another speaker
            vtext = {r["my"].strip() for r in val}
            tr = [r for r in out if r["id"] not in vids and r["my"].strip() not in vtext]
            json.dump(tr, open(os.path.join(OUT, "my_train.json"), "w", encoding="utf-8"), ensure_ascii=False)
            json.dump(val, open(os.path.join(OUT, "my_val.json"), "w", encoding="utf-8"), ensure_ascii=False)
            print("train %d, val %d (dropped %d train rows sharing a val sentence)" % (len(tr), len(val), len(out) - len(val) - len(tr)), flush=True)


if __name__ == "__main__":
    main()
