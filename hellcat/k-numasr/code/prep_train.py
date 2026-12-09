"""Hellcat / K-NumASR: training and development lists.

synthetic : syn_text.csv + syn_audio/<id>.wav (three local TTS systems). A clip is kept only when the base Qwen3-ASR reads it
            back close to the sentence that was given to the TTS (Hangul-only CER vs the spoken form <= --max_cer), so
            mispronounced numbers are not trained on.  5 % of the sentences are held out as syn_dev.
FLEURS    : ko_kr TRAIN split only (the benchmark uses FLEURS dev+test).  Target = raw transcription (written numbers).
            120 sentences that contain digits are held out (all their recordings) as fleurs_dev.
Benchmark sentences are never in any list.

  python prep_train.py --max_cer 0.25
"""
import argparse, csv, hashlib, json, os, random, re

import soundfile as sf

T = r"hellcat_data\t_num"
KN = r"K-NumASR"


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def hangul(s):
    return re.sub(r"[^가-힣]", "", s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_cer", type=float, default=0.25)
    ap.add_argument("--readback", default=os.path.join(T, "syn_readback.json"))
    a = ap.parse_args()
    import jiwer
    bench = {r["text"] for r in csv.DictReader(open(os.path.join(KN, "data/synthetic/metadata.csv"), encoding="utf-8"))}
    bench |= {r["text"] for r in csv.DictReader(open(os.path.join(KN, "data/fleurs_num/metadata.csv"), encoding="utf-8"))}
    rb = json.load(open(a.readback, encoding="utf-8"))
    tr, dv, drop = [], [], 0
    for r in csv.DictReader(open(os.path.join(T, "syn_text.csv"), encoding="utf-8")):
        p = os.path.join(T, "syn_audio", r["id"] + ".wav")
        if not os.path.exists(p) or r["id"] not in rb or r["text"] in bench:
            continue
        c = jiwer.cer(hangul(r["spoken"]), hangul(rb[r["id"]]) or "x")
        if c > a.max_cer:
            drop += 1
            continue
        i = sf.info(p)
        row = {"id": r["id"], "category": r["category"], "audio": p, "text": r["text"], "dur": round(i.frames / i.samplerate, 2)}
        (dv if h(r["id"]) % 20 == 0 else tr).append(row)
    print("synthetic: train %d, dev %d, dropped by read-back %d" % (len(tr), len(dv), drop))
    rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(T, "fleurs", "train.tsv"), encoding="utf-8")]
    ids_num = sorted({x[0] for x in rows if re.search(r"\d", x[2])})
    rng = random.Random(2026)
    hold = set(rng.sample(ids_num, 120))
    ftr, fdv = [], []
    for x in rows:
        p = os.path.join(T, "fleurs", "train", x[1])
        if not os.path.exists(p) or x[2] in bench:
            continue
        i = sf.info(p)
        row = {"id": "fl_" + x[1][:-4], "category": "fleurs", "audio": p, "text": x[2], "dur": round(i.frames / i.samplerate, 2)}
        (fdv if x[0] in hold else ftr).append(row)
    fdv = [r for r in fdv if re.search(r"\d", r["text"])]
    print("FLEURS train: train %d (with digits %d), dev %d" % (len(ftr), sum(bool(re.search(r"\d", r["text"])) for r in ftr), len(fdv)))
    with open(os.path.join(T, "train.jsonl"), "w", encoding="utf-8") as f:
        for r in tr + ftr:
            if r["dur"] <= 25:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for name, rs in (("dev_syn", dv), ("dev_fleurs", fdv)):
        with open(os.path.join(T, name + ".csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["id", "category", "text", "audio"])
            w.writeheader()
            w.writerows({"id": r["id"], "category": r["category"], "text": r["text"], "audio": r["audio"]} for r in rs)
    print("wrote train.jsonl (%d), dev_syn.csv (%d), dev_fleurs.csv (%d)" % (len(tr) + len(ftr), len(dv), len(fdv)))


if __name__ == "__main__":
    main()
