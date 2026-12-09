"""Hellcat / CampusVoice-RT: exact replay of the adaptive endpointer over recorded VAD probabilities and partials
(replay_build.py), for any endpointer setting; the final transcript of each (utterance, endpoint) is decoded once
with SenseVoiceSmall and cached.  Latency = endpoint time + one final pass (its measured cost + margin).

  python replay_tune.py            # grid; SPLIT=even|odd|all restricts utterances by source index parity
"""
import itertools, json, os, re, sys, time

import numpy as np
import soundfile as sf

REPO = os.environ.get("CV_REPO", r"asr-challenge")
AUD = os.environ.get("CV_AUD", r"hellcat_data\t08_cv\eval")
RD = os.environ.get("CV_OUT", r"hellcat_data\t08_cv\replay")
sys.path.insert(0, REPO)
from evaluation.metrics import CERAccumulator
from evaluation.latency import percentile
from participants.adaptive_silero import FINAL_ENDINGS, looks_complete
from participants.hellcat_sensevoice import clean_text

SR, WIN, CHUNK, PREROLL = 16000, 512, 8000, 3200
NOISY = ["snr20", "snr10", "snr5", "snr0"]
MARGIN = float(os.environ.get("MARGIN", "0.03"))   # extra seconds on top of the measured final-pass cost


def load():
    man = {}
    for l in open(os.path.join(REPO, "data/eval/manifest.jsonl"), encoding="utf-8"):
        m = json.loads(l)
        man[m["id"]] = m
    import glob
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(RD, "rec_[0-9].jsonl"))) for l in open(f, encoding="utf-8")]
    split = os.environ.get("SPLIT", "all")
    if split != "all":
        par = 0 if split == "even" else 1
        recs = [r for r in recs if int(r["id"].split("_")[1]) % 2 == par]
    return man, recs


def endpoint(r, P):
    """Returns (end_detect sample or None). Mirrors AdaptiveSileroEndpointer.feed + the simulator's chunking."""
    if r["start"] is None:
        return None
    text_at = {b: clean_text(t) for b, t, _ in r["partials"]}
    triggered = confirmed = False
    temp_end = 0
    prev_text = None
    for j, p in enumerate(r["probs"]):
        pos = (j + 1) * WIN
        if not triggered:
            if p >= P["start"]:
                triggered = True
            continue
        if not confirmed and p >= P["es"]:
            confirmed = True
        sp = P["es"] if confirmed else P["start"]
        si = P["sil"] if confirmed else P["start"] - 0.15
        if p >= sp:
            temp_end = 0
        elif p < si:
            if not temp_end:
                temp_end = pos
            else:
                c = (pos - 1) // CHUNK
                text = text_at.get(c * CHUNK, "")
                req = P["ms"] if looks_complete(text, P["endings"]) else P["msi"]
                if P.get("ms_stable") is not None and looks_complete(text, P["endings"]):
                    prev = text_at.get((c - 1) * CHUNK)
                    if prev is not None and re.sub(r"\s", "", prev) == re.sub(r"\s", "", text):
                        req = P["ms_stable"]
                if pos - temp_end >= SR * req / 1000:
                    return pos
    return None


class Decoder:
    def __init__(self):
        self.path = os.path.join(RD, "final_cache.json")
        self.cache = json.load(open(self.path, encoding="utf-8")) if os.path.exists(self.path) else {}
        self.asr = None

    def need(self, keys, man):
        miss = [k for k in keys if k not in self.cache]
        if not miss:
            return
        if self.asr is None:
            from participants.hellcat_sensevoice import SenseVoiceStream
            self.asr = SenseVoiceStream({"model": "FunAudioLLM/SenseVoiceSmall", "asr": {"params": {"checkpoint": os.environ.get("SV_CKPT")}}, "postprocess": {"collapse_repeats": True}})
        t0 = time.time()
        for k in miss:
            uid, a, b = k.split("|")
            x, _ = sf.read(os.path.join(AUD, man[uid]["audio"]), dtype="float32")
            w = time.perf_counter()
            txt = self.asr.transcribe(x[int(a):int(b)], SR)
            self.cache[k] = [txt, round(time.perf_counter() - w, 4)]
        json.dump(self.cache, open(self.path, "w", encoding="utf-8"), ensure_ascii=False)
        print("  decoded %d finals (%.0f s)" % (len(miss), time.time() - t0), flush=True)


def evaluate(P, man, recs, dec, verbose=False):
    rows = []
    for r in recs:
        m = man[r["id"]]
        if r["start"] is None:
            rows.append((m, "", r["n"] / SR + 0.0, None))
            continue
        gate = max(0, r["start"] - PREROLL)
        e = endpoint(r, P)
        end = e if e is not None else r["n"]
        rows.append((m, "%s|%d|%d" % (r["id"], gate, end), end / SR, e))
    dec.need({k for _, k, _, _ in rows if k}, man)
    out = {}
    for c in ["clean"] + NOISY:
        acc, lat, early = CERAccumulator(), [], 0
        for m, k, tend, e in rows:
            if m["condition"] != c:
                continue
            txt, cost = dec.cache[k] if k else ("", 0.0)
            txt = clean_text(txt)
            acc.add(m["text"], txt)
            lat.append(tend + cost + MARGIN - m["speech_end"])
            early += (tend < m["speech_end"])
        out[c] = dict(cer=acc.cer, p90=percentile(lat, 90), early=100 * early / max(1, len(lat)))
    out["noisy_cer"] = float(np.mean([out[c]["cer"] for c in NOISY]))
    out["p90_max"] = max(out[c]["p90"] for c in NOISY)
    return out


def fmt(P, o):
    return ("ms %4d msi %4d stab %4s es %.2f sil %.2f | noisy CER %.2f | p90max %.3f | %s" %
            (P["ms"], P["msi"], P.get("ms_stable"), P["es"], P["sil"], o["noisy_cer"], o["p90_max"],
             " ".join("%s %.1f/%.2f/%.0f%%" % (c, o[c]["cer"], o[c]["p90"], o[c]["early"]) for c in ["clean"] + NOISY)))


def main():
    man, recs = load()
    print("utterances", len(recs), flush=True)
    dec = Decoder()
    base = dict(start=0.5, es=0.8, sil=0.65, ms=500, msi=800, endings=FINAL_ENDINGS)
    grid = json.loads(os.environ["GRID"]) if os.environ.get("GRID") else None
    if grid is None:
        grid = dict(ms=[400, 450, 500, 550], msi=[800, 900, 1000, 1100], es=[0.8], sil=[0.65])
    keys = list(grid)
    res = []
    for vals in itertools.product(*[grid[k] for k in keys]):
        P = dict(base, **dict(zip(keys, vals)))
        o = evaluate(P, man, recs, dec)
        res.append((P, o))
        print(fmt(P, o), flush=True)
    lim = float(os.environ.get("P90_LIMIT", "0.92"))
    ok = [x for x in res if x[1]["p90_max"] <= lim]
    print("\nbest with p90_max <= %.2f:" % lim)
    for P, o in sorted(ok, key=lambda x: x[1]["noisy_cer"])[:8]:
        print("  " + fmt(P, o))


if __name__ == "__main__":
    main()
