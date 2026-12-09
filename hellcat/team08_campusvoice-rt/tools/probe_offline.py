"""Hellcat / CampusVoice-RT: offline accuracy of candidate recognizers on oracle speech segments
(manifest speech_start-0.2 s .. speech_end+0.3 s), i.e. without endpointing effects.  Diagnostic only.

  python probe_offline.py sv wt wl
"""
import json, os, sys, time
import numpy as np, soundfile as sf

REPO = r"asr-challenge"
AUD = r"hellcat_data\t08_cv\eval"
OUT = r".\probe"
sys.path.insert(0, REPO)
from evaluation.metrics import cer
from evaluation.normalizer import normalize_nospace

man = [json.loads(l) for l in open(os.path.join(REPO, "data/eval/manifest.jsonl"), encoding="utf-8")]
LIM = int(os.environ.get("LIM", "0"))
if LIM:
    man = [m for m in man if int(m["id"].split("_")[1]) < LIM]


def seg(m):
    x, sr = sf.read(os.path.join(AUD, m["audio"]), dtype="float32")
    a, b = int(max(0, m["speech_start"] - 0.2) * sr), int(min(len(x) / sr, m["speech_end"] + 0.3) * sr)
    return x[a:b]


def run_sv():
    from funasr import AutoModel
    from funasr.utils.postprocess_utils import rich_transcription_postprocess
    am = AutoModel(model="FunAudioLLM/SenseVoiceSmall", hub="hf", device="cuda:0", disable_update=True)
    def f(x):
        r = am.generate(input=x, cache={}, language="ko", use_itn=False, batch_size_s=60)
        return rich_transcription_postprocess(r[0]["text"]).strip()
    return f


def run_fw(name):
    from faster_whisper import WhisperModel
    m = WhisperModel(name, device="cuda", compute_type="float16")
    def f(x):
        s, _ = m.transcribe(x, language="ko", beam_size=1, without_timestamps=True, condition_on_previous_text=False, vad_filter=False)
        return "".join(t.text for t in s).strip()
    return f


SYS = {"sv": run_sv, "wt": lambda: run_fw("deepdml/faster-whisper-large-v3-turbo-ct2"), "wl": lambda: run_fw("Systran/faster-whisper-large-v3")}
os.makedirs(OUT, exist_ok=True)
for key in sys.argv[1:]:
    f = SYS[key]()
    f(seg(man[0]))
    hyp, t0, tt = {}, time.time(), []
    for m in man:
        x = seg(m)
        w = time.perf_counter(); hyp[m["id"]] = f(x); tt.append(time.perf_counter() - w)
    json.dump(hyp, open(os.path.join(OUT, key + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
    res = {}
    for c in ["clean", "snr20", "snr10", "snr5", "snr0"]:
        ms = [m for m in man if m["condition"] == c]
        res[c] = 100 * cer([normalize_nospace(m["text"]) for m in ms], [normalize_nospace(hyp[m["id"]]) for m in ms])
    noisy = np.mean([res[c] for c in ["snr20", "snr10", "snr5", "snr0"]])
    print("%-3s noisy %.2f | %s | decode p50 %.3f p90 %.3f s | %.0f s" % (key, noisy, " ".join("%s %.2f" % kv for kv in res.items()),
          np.percentile(tt, 50), np.percentile(tt, 90), time.time() - t0), flush=True)
