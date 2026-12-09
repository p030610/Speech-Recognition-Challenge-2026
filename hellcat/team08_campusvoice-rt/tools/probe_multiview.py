"""Hellcat / CampusVoice-RT: does character-level voting over SenseVoice passes at several playback speeds help?
Oracle speech segments (manifest speech_start-0.2 .. speech_end+0.3); diagnostic only."""
import difflib, json, os, re, sys, time
import numpy as np, soundfile as sf
REPO = os.environ["CV_REPO"]; AUD = os.environ["CV_AUD"]
sys.path.insert(0, REPO)
from evaluation.metrics import cer, levenshtein
from evaluation.normalizer import normalize_nospace
from participants.hellcat_sensevoice import SenseVoiceStream
from scipy.signal import resample_poly


def mbr(h):
    n = [x.replace(" ", "") for x in h]
    return min(range(len(h)), key=lambda a: sum(levenshtein(n[b], n[a]) / max(1, len(n[b])) for b in range(len(h)) if b != a))


def rover(hyps):
    p = mbr(hyps); raw = hyps[p]; P = raw.replace(" ", "")
    if not P: return raw
    slot = [dict() for _ in P]; gap = [dict() for _ in range(len(P) + 1)]; tot = len(hyps)
    for k, h in enumerate(hyps):
        H = h.replace(" ", "")
        if k == p:
            for i, ch in enumerate(P): slot[i][ch] = slot[i].get(ch, 0) + 1
            continue
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, P, H, autojunk=False).get_opcodes():
            if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
                for d in range(i2 - i1): slot[i1 + d][H[j1 + d]] = slot[i1 + d].get(H[j1 + d], 0) + 1
            elif tag == "insert": gap[i1][H[j1:j2]] = gap[i1].get(H[j1:j2], 0) + 1
            else:
                slot[i1][H[j1:j2]] = slot[i1].get(H[j1:j2], 0) + 1
                for i in range(i1 + 1, i2): slot[i][""] = slot[i].get("", 0) + 1
    gp = lambda g: (lambda s, v: s if v > tot / 2 else "")(*max(g.items(), key=lambda kv: kv[1])) if g else ""
    chars = [gp(gap[i]) + max(slot[i].items(), key=lambda kv: (kv[1], kv[0] == P[i]))[0] for i in range(len(P))]
    res, idx = [], 0
    for ch in raw:
        if ch == " ": res.append(" ")
        else: res.append(chars[idx]); idx += 1
    return re.sub(r"\s+", " ", "".join(res) + gp(gap[len(P)])).strip()


s = SenseVoiceStream({"model": "FunAudioLLM/SenseVoiceSmall", "asr": {"params": {}}})
man = [json.loads(l) for l in open(os.path.join(REPO, "data/eval/manifest.jsonl"), encoding="utf-8")]
SP = [0.9, 0.95, 1.0, 1.05, 1.1]
H = {}
t0 = time.time()
for m in man:
    x, sr = sf.read(os.path.join(AUD, m["audio"]), dtype="float32")
    a, b = int(max(0, m["speech_start"] - 0.2) * sr), int(min(len(x) / sr, m["speech_end"] + 0.3) * sr)
    seg = x[a:b]
    H[m["id"]] = {sp: s._pass(seg if sp == 1.0 else resample_poly(seg, int(round(16000 / sp)), 16000).astype(np.float32))[0] for sp in SP}
json.dump(H, open("multiview.json", "w", encoding="utf-8"), ensure_ascii=False)
for name, f in [("1.0", lambda h: h[1.0]), ("rover3", lambda h: rover([h[1.0], h[0.9], h[1.1]])), ("rover5", lambda h: rover([h[k] for k in SP]))]:
    row = {c: cer([m["text"] for m in man if m["condition"] == c], [f(H[m["id"]]) for m in man if m["condition"] == c]) for c in ["clean", "snr20", "snr10", "snr5", "snr0"]}
    print(name, "noisy %.2f" % np.mean([row[c] for c in ["snr20", "snr10", "snr5", "snr0"]]), " ".join("%s %.2f" % kv for kv in row.items()), flush=True)
print("%.0f s" % (time.time() - t0))
