"""Hellcat / CampusVoice-RT: replay of the Hellcat endpointer (participants/hellcat_endpointer.py) over recorded VAD
probabilities, window powers and per-chunk SenseVoice passes (replay_build.py -> rec2_*.jsonl, energy_build.py).

The endpoint is whichever comes first:
  * VAD rule (as S1/W6): silence timer with end thresholds es/sil; required silence ms (text looks complete) or msi.
  * CTC rule, checked at every chunk end after the recognizer's pass over the buffer: the recognizer has emitted only
    blanks for >= tc s (text looks complete) or >= ti s (not complete).
ms and tc can depend on an SNR estimate (pre-speech noise power vs power of confident speech windows so far):
linear between (snr_lo -> *_lo) and (snr_hi -> *_hi).
Latency = endpoint time + PASS_SEC (one pass) + MARGIN.  Final text: the chunk-end pass itself (CTC rule) or a pass
over the buffer up to the VAD endpoint (cached decode).
"""
import glob, itertools, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import replay_tune as rt
from evaluation.metrics import CERAccumulator
from evaluation.latency import percentile
from participants.adaptive_silero import FINAL_ENDINGS, looks_complete
from participants.hellcat_sensevoice import clean_text

SR, WIN, CHUNK, PREROLL = 16000, 512, 8000, 3200
NOISY = ["snr20", "snr10", "snr5", "snr0"]
PASS_SEC = float(os.environ.get("PASS_SEC", "0.10"))
MARGIN = float(os.environ.get("MARGIN", "0.03"))


def load():
    man = {}
    for l in open(os.path.join(rt.REPO, "data/eval/manifest.jsonl"), encoding="utf-8"):
        m = json.loads(l)
        man[m["id"]] = m
    recs = [json.loads(l) for f in sorted(glob.glob(os.path.join(rt.RD, "rec2_[0-9].jsonl"))) for l in open(f, encoding="utf-8")]
    E = json.load(open(os.path.join(rt.RD, "energy.json")))
    split = os.environ.get("SPLIT", "all")
    if split != "all":
        par = 0 if split == "even" else 1
        recs = [r for r in recs if int(r["id"].split("_")[1]) % 2 == par]
    for r in recs:
        r["E"] = E[r["id"]]
        r["P"] = {b: (clean_text(t), tb) for b, t, tb, _ in r["partials"]}
    return man, recs


def interp(snr, P, key):
    lo, hi = P.get(key + "_lo"), P.get(key + "_hi")
    if lo is None or hi is None or snr is None:
        return P[key]
    a = min(1.0, max(0.0, (snr - P["snr_lo"]) / (P["snr_hi"] - P["snr_lo"])))
    return lo + a * (hi - lo)


def endpoint(r, P):
    """(end sample, rule) or (None, None)."""
    if r["start"] is None:
        return None, None
    probs, E = r["probs"], r["E"]
    triggered = confirmed = False
    temp_end = 0
    j0 = None
    sp_pow = []
    noise = None
    snr = None
    for j, p in enumerate(probs):
        pos = (j + 1) * WIN
        if not triggered:
            if p >= P["start"]:
                triggered = True
                j0 = j
                k = max(1, j - 2)
                noise = 10 * np.log10(np.mean(10 ** (np.array(E[:k]) / 10))) if j >= 3 else None
            continue
        if p >= 0.8 and j < len(E):
            sp_pow.append(10 ** (E[j] / 10))
            if noise is not None:
                snr = 10 * np.log10(np.mean(sp_pow)) - noise
        if not confirmed and p >= P["es"]:
            confirmed = True
        spt = P["es"] if confirmed else P["start"]
        sit = P["sil"] if confirmed else P["start"] - 0.15
        c = (pos - 1) // CHUNK
        prev_text = r["P"].get(c * CHUNK, ("", None))[0]
        if p >= spt:
            temp_end = 0
        elif p < sit:
            if not temp_end:
                temp_end = pos
            else:
                req = interp(snr, P, "ms") if looks_complete(prev_text, FINAL_ENDINGS) else interp(snr, P, "msi")
                if pos - temp_end >= SR * req / 1000:
                    r["_sil"] = pos - temp_end + WIN
                    return pos, "vad"
        # chunk end reached inside this window? -> the CTC rule at that chunk end
        b = (c + 1) * CHUNK
        if pos <= b < pos + WIN or (j == len(probs) - 1):
            if j == len(probs) - 1:
                b = max(r["P"]) if r["P"] else b
            if b in r["P"] and P.get("tc") is not None:
                text, tb = r["P"][b]
                if text:
                    need = interp(snr, P, "tc") if looks_complete(text, FINAL_ENDINGS) else P["ti"]
                    if tb >= need:
                        return b, "ctc"
    return None, None


def evaluate(P, man, recs, dec):
    rows = []
    for r in recs:
        m = man[r["id"]]
        if r["start"] is None:
            rows.append((m, None, None, r["n"] / SR, None))
            continue
        gate = max(0, r["start"] - PREROLL)
        e, rule = endpoint(r, P)
        if e is None:
            e, rule = r["n"], "eof"
        prev = ((e - 1) // CHUNK) * CHUNK
        if rule == "vad" and P.get("reuse") is not None and prev in r["P"] and r["_sil"] - (e - prev) >= SR * P["reuse"] / 1000:
            rows.append((m, None, r["P"][prev][0], e / SR, "reuse"))
        elif rule == "ctc":
            rows.append((m, None, r["P"][e][0], e / SR, rule))
        else:
            rows.append((m, "%s|%d|%d" % (r["id"], gate, e), None, e / SR, rule))
    dec.need({k for _, k, _, _, _ in rows if k}, man)
    out = {}
    for c in ["clean"] + NOISY:
        acc, lat, early, nctc = CERAccumulator(), [], 0, 0
        for m, k, txt, tend, rule in rows:
            if m["condition"] != c:
                continue
            if k:
                txt = clean_text(dec.cache[k][0])
            acc.add(m["text"], txt or "")
            lat.append(tend + (0.0 if rule == "reuse" else PASS_SEC) + MARGIN - m["speech_end"])
            early += (tend < m["speech_end"])
            nctc += rule == "reuse"
        out[c] = dict(cer=acc.cer, p90=percentile(lat, 90), early=100 * early / max(1, len(lat)), ctc=100 * nctc / max(1, len(lat)),
                      over=100 * sum(x > 1.0 for x in lat) / max(1, len(lat)))
    out["noisy_cer"] = float(np.mean([out[c]["cer"] for c in NOISY]))
    out["p90_max"] = max(out[c]["p90"] for c in NOISY)
    out["over_max"] = max(out[c]["over"] for c in NOISY)
    return out


SHOW = ["ms_lo", "ms_hi", "msi_lo", "msi_hi", "snr_hi", "tc", "es", "sil"]


def fmt(P, o):
    par = " ".join("%s=%s" % (k, P[k]) for k in SHOW if P.get(k) is not None)
    return "%s | noisy %.2f p90max %.3f over1s max %.1f%% | %s" % (par, o["noisy_cer"], o["p90_max"], o["over_max"], " ".join(
        "%s %.1f/%.2f/>1s %.0f%%" % (c, o[c]["cer"], o[c]["p90"], o[c]["over"]) for c in ["clean"] + NOISY))


def main():
    man, recs = load()
    print("utterances", len(recs), flush=True)
    dec = rt.Decoder()
    base = dict(start=0.5, es=0.8, sil=0.65, ms=400, msi=2500, tc=None, ti=1.5, snr_lo=5.0, snr_hi=25.0)
    base.update(json.loads(os.environ.get("BASE", "{}")))
    grid = json.loads(os.environ.get("GRID", '{"tc":[0.4,0.5,0.6,0.7]}'))
    keys = list(grid)
    res = []
    for vals in itertools.product(*[grid[k] for k in keys]):
        P = dict(base, **dict(zip(keys, vals)))
        o = evaluate(P, man, recs, dec)
        res.append((P, o))
        print(fmt(P, o), flush=True)
    lim = float(os.environ.get("P90_LIMIT", "0.92"))
    print("\nbest with p90_max <= %.2f:" % lim)
    for P, o in sorted([x for x in res if x[1]["p90_max"] <= lim], key=lambda x: x[1]["noisy_cer"])[:8]:
        print("  " + fmt(P, o))


if __name__ == "__main__":
    main()
