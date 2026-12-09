"""Hellcat / CampusVoice-RT: record, once per utterance, everything an endpointer decision depends on, so endpointer
settings can be replayed exactly without the GPU:

  * Silero VAD probability of every 32 ms window (the same stateful model call as participants/adaptive_silero.py)
  * the gate (speech start at start_threshold, preroll) and the partial transcript after every 0.5 s chunk push
    (SenseVoiceStream re-transcribes the whole buffer), i.e. what `system.text` is when each chunk's windows are fed

Output: hellcat_data/t08_cv/replay/rec.jsonl  (one line per utterance)
"""
import json, os, sys, time

import numpy as np
import soundfile as sf
import torch

REPO = os.environ.get("CV_REPO", r"asr-challenge")
AUD = os.environ.get("CV_AUD", r"hellcat_data\t08_cv\eval")
OUT = os.environ.get("CV_OUT", r"hellcat_data\t08_cv\replay")
sys.path.insert(0, REPO)
from participants.hellcat_sensevoice import SenseVoiceStream

SR, WIN, CHUNK, PREROLL, PAD = 16000, 512, 8000, 3200, 480   # speech_pad 30 ms
START_THR = 0.5


def main():
    from silero_vad import load_silero_vad
    os.makedirs(OUT, exist_ok=True)
    man = [json.loads(l) for l in open(os.path.join(REPO, "data/eval/manifest.jsonl"), encoding="utf-8")]
    sk, sn = (int(v) for v in os.environ.get("SHARD", "0/1").split("/"))
    man = [m for i, m in enumerate(man) if i % sn == sk]
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    path = os.path.join(OUT, "rec2.jsonl" if sn == 1 else "rec2_%d.jsonl" % sk)
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["id"] for l in open(path, encoding="utf-8")}
    vad = load_silero_vad()
    asr = SenseVoiceStream({"model": "FunAudioLLM/SenseVoiceSmall", "asr": {"params": {"decode_every_sec": 0.5, "checkpoint": os.environ.get("SV_CKPT")}}})
    fo = open(path, "a", encoding="utf-8")
    t0 = time.time()
    for k, m in enumerate(man):
        if m["id"] in done:
            continue
        x, sr = sf.read(os.path.join(AUD, m["audio"]), dtype="float32")
        assert sr == SR
        vad.reset_states()
        probs = []
        with torch.no_grad():
            for i in range(0, len(x) - WIN + 1, WIN):
                probs.append(round(vad(torch.from_numpy(np.ascontiguousarray(x[i:i + WIN])), SR).item(), 4))
        # gate: first window with prob >= START_THR
        start = None
        for j, p in enumerate(probs):
            if p >= START_THR:
                pos = (j + 1) * WIN
                start = int(max(0, pos - PAD - WIN))
                break
        partials = []  # [chunk_end_sample, text, decode_seconds]
        if start is not None:
            asr.reset()
            gate = max(0, start - PREROLL)
            start_chunk = ((j + 1) * WIN - 1) // CHUNK          # chunk in which the start window arrived
            for c in range(start_chunk, (len(x) + CHUNK - 1) // CHUNK):
                b = min(len(x), (c + 1) * CHUNK)
                w = time.perf_counter()
                text, tb = asr._pass(x[gate:b])                 # the pass the endpointer runs at every chunk end
                partials.append([b, text, round(tb, 3), round(time.perf_counter() - w, 4)])
        fo.write(json.dumps(dict(id=m["id"], n=len(x), start=start, probs=probs, partials=partials), ensure_ascii=False) + "\n")
        fo.flush()
        if k % 100 == 0:
            print("%d/%d (%.0f s)" % (k, len(man), time.time() - t0), flush=True)
    print("EXIT", time.time() - t0)


if __name__ == "__main__":
    main()
