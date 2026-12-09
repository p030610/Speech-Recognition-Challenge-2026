import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay_tune2 as t2
from participants.adaptive_silero import FINAL_ENDINGS, looks_complete
man, recs = t2.load()
P = dict(start=0.5, es=0.8, sil=0.65, ms=400, msi=2500, ms_lo=400, ms_hi=700, snr_lo=5.0, snr_hi=25.0, tc=None, ti=9)
cond = sys.argv[1]
kinds = {}
for r in recs:
    m = man[r["id"]]
    if m["condition"] != cond or r["start"] is None: continue
    e, rule = t2.endpoint(r, P)
    if e is None or e / 16000 >= m["speech_end"]: continue
    c = (e - 1) // 8000
    txt = r["P"].get(c * 8000, ("", 0))[0]
    comp = looks_complete(txt, FINAL_ENDINGS)
    k = ("complete" if comp else "incomplete") + "/" + m["source"]
    kinds[k] = kinds.get(k, 0) + 1
    if len(sys.argv) > 2:
        print(r["id"], "cut %.2fs early" % (m["speech_end"] - e / 16000), "| ...%s | ref ...%s" % (txt[-18:], m["text"][-30:]))
print(kinds)
