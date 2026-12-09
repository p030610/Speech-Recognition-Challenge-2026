"""Hellcat / K-NumASR: score a model on MY development sets (synthetic held-out + FLEURS-train held-out) with the
benchmark's own metrics (knumasr/metrics.py) and its +K-ITN variant.  The benchmark set is not used here.

  python eval_dev.py <pred jsonl> [<pred jsonl> ...]
"""
import json, os, sys

KN = r"K-NumASR"
sys.path.insert(0, KN)
from knumasr.itn import korean_itn  # noqa: E402
from knumasr.metrics import aggregate, score_utterance  # noqa: E402

for p in sys.argv[1:]:
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    for itn in (False, True):
        sc = [dict(score_utterance(r["ref"], korean_itn(r["hyp"]) if itn else r["hyp"]), category=r["category"]) for r in rows]
        syn = aggregate([s for s in sc if s["category"] != "fleurs"])
        fl = aggregate([s for s in sc if s["category"] == "fleurs"])
        al = aggregate(sc)
        print("%-40s %-6s | NEM %.1f (syn %.1f, fleurs %.1f) | DER %.1f | CER %.1f | n %d" % (
            os.path.basename(p), "+K-ITN" if itn else "", al["NEM"], syn.get("NEM", 0), fl.get("NEM", 0), al["DER"], al["CER"], al["n"]))
