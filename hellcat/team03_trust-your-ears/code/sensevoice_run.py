"""Hellcat / TYE: SenseVoiceSmall transcripts of every Train and Eval utterance at five playback speeds (audio only).

Output: vast_out/sensevoice.json  {split: {utt_id: {speed: text}}}
"""
import json, os, sys, time

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("HC_DATA", os.path.join(os.environ.get("HC_ROOT", os.path.dirname(HERE)), "data"))
OUT = os.path.join(os.environ.get("HC_OUT", os.path.join(os.environ.get("HC_ROOT", os.path.dirname(HERE)), "out")), "sensevoice.json")
SPEEDS = [0.9, 0.95, 1.0, 1.05, 1.1]


def resample(x, sr, speed):
    from math import gcd
    from scipy.signal import resample_poly
    tgt = int(round(16000 / speed))
    g = gcd(sr, tgt)
    return resample_poly(x, tgt // g, sr // g).astype(np.float32)


def main():
    from funasr import AutoModel
    from funasr.utils.postprocess_utils import rich_transcription_postprocess
    m = AutoModel(model="FunAudioLLM/SenseVoiceSmall", hub="hf", device="cuda:0", disable_update=True)
    res = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    t0 = time.time()
    for split in ("train", "eval"):
        inp = json.load(open(os.path.join(DATA, split, "inputs.json"), encoding="utf-8"))
        items = inp["items"]
        res.setdefault(split, {})
        for k, it in enumerate(items):
            uid = it["id"]
            if uid in res[split] and len(res[split][uid]) == len(SPEEDS):
                continue
            p = os.path.join(DATA, split, "audio", it.get("audio", uid + ".wav").split("/")[-1])
            if not os.path.exists(p):
                cands = [f for f in os.listdir(os.path.join(DATA, split, "audio")) if f.startswith(uid)]
                p = os.path.join(DATA, split, "audio", cands[0])
            x, sr = sf.read(p, dtype="float32", always_2d=False)
            if x.ndim > 1:
                x = x.mean(1)
            out = {}
            for s in SPEEDS:
                y = resample(x, sr, s)
                r = m.generate(input=y, cache={}, language="ko", use_itn=False, batch_size_s=60)
                out[str(s)] = rich_transcription_postprocess(r[0]["text"]).strip()
            res[split][uid] = out
            if k % 50 == 0:
                print("  %s %d/%d (%.0f s) %s" % (split, k, len(items), time.time() - t0, out["1.0"][:40]), flush=True)
                json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    print("EXIT", {s: len(v) for s, v in res.items()}, "%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
