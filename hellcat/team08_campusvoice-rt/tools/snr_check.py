import json, glob, numpy as np
E = json.load(open(r"hellcat_data\t08_cv\replay\energy.json"))
man = {json.loads(l)["id"]: json.loads(l) for l in open(r"asr-challenge\data\eval\manifest.jsonl", encoding="utf-8")}
recs = [json.loads(l) for f in sorted(glob.glob(r"hellcat_data\t08_cv\replay\rec_[0-9].jsonl")) for l in open(f, encoding="utf-8")]
def est(r, upto_s=2.0):
    e = np.array(E[r["id"]]); pr = np.array(r["probs"]); n = min(len(e), len(pr))
    j0 = next((j for j, p in enumerate(pr) if p >= 0.5), None)
    if j0 is None or j0 < 3: return None
    noise = 10 * np.log10(np.mean(10 ** (e[:max(1, j0 - 2)] / 10)))
    lim = j0 + int(upto_s * 16000 / 512)
    sp = [e[j] for j in range(j0, min(n, lim)) if pr[j] >= 0.8]
    if not sp: return None
    return 10 * np.log10(np.mean(10 ** (np.array(sp) / 10))) - noise
by = {}
for r in recs:
    s = est(r)
    if s is not None: by.setdefault(man[r["id"]]["condition"], []).append(s)
for c in ["clean", "snr20", "snr10", "snr5", "snr0"]:
    v = np.array(by[c]); print(c, len(v), "p5 %.1f p25 %.1f p50 %.1f p75 %.1f p95 %.1f" % tuple(np.percentile(v, [5, 25, 50, 75, 95])))
