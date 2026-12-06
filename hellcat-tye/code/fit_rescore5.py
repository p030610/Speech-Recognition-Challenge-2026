"""Stage 3 decision model, round 5: the fusion includes SenseVoiceSmall (five speeds); features file chosen by FEATS_FILE.
Stage 3 decision model: accept or reject each proposed edit of the ROVER transcript.
Fitted on Train only (grouped cross-validation by utterance); Eval references are used only to score the result."""
import os, sys, json, itertools
import numpy as np
here = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HC_DATA", os.path.join(os.environ.get("HC_ROOT", os.path.dirname(here)), "data")); os.environ.setdefault("HC_OUT", os.path.join(os.environ.get("HC_ROOT", os.path.dirname(here)), "out"))
os.environ.setdefault("HC_REPO", os.path.join(os.environ.get("HC_ROOT", os.path.dirname(here)), "TURST-YOUR-EARS"))
sys.path.insert(0, os.path.join(here, "colab")); import hc, rs
sys.stdout.reconfigure(encoding="utf-8")
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

FEATS_FILE = os.environ.get("FEATS_FILE", "rescore_feats_sv0.5.json")
F = json.load(open(os.path.join(hc.OUT, FEATS_FILE), encoding="utf-8"))
SV = json.load(open(os.path.join(hc.OUT, "sensevoice.json"), encoding="utf-8"))
USE_SV = os.environ.get("USE_SV", "1") == "1"


def sv_feats(s, i, base, alt_text, a):
    views = [hc.normalize(t) for t in SV[s][i].values()]
    b, t = hc.normalize(base), hc.normalize(alt_text)
    db = np.array([hc.distance(v, b) for v in views], float)
    da = np.array([hc.distance(v, t) for v in views], float)
    old, new = hc.normalize(a["old"]), hc.normalize(a["alt"])
    return [float((db - da).mean()), float((da < db).sum()), float((da > db).sum()), float(da.min() - db.min()),
            float(sum(new in v for v in views)) if new else -1.0, float(sum(old in v for v in views)) if old else -1.0]
SC, NS = F["scores"], len(F["names"])
REFS = {s: hc.load_split(s)[1] for s in ("train", "eval")}
FEATS = sorted(SC)
print("score features:", FEATS, "| systems:", F["names"])


def sc(k, i, t):
    return SC[k][(i + "\t" + t) if k.startswith("am_") else t]


def rows(s):
    X, G, meta = [], [], []
    for i, v in F["data"][s].items():
        r = hc.normalize(REFS[s][i]); d0 = hc.distance(r, hc.normalize(v["base"]))
        for a in v["alts"]:
            x = [a["share_alt"], a["share_keep"], a["share_alt"] - a["share_keep"], len(a["alt"]) - len(a["old"]),
                 float(a["i1"] == a["i2"]), float(a["alt"] == ""), min(len(a["old"]), 4), min(len(a["alt"]), 4)]
            for k in FEATS:
                b, t = sc(k, i, v["base"]), sc(k, i, a["text"])
                x += [t[0] - b[0], t[0] / max(1, t[1]) - b[0] / max(1, b[1])]
            vot = [0.0] * NS
            for k in a["voters"]:
                vot[k] = 1.0
            X.append(x + vot + (sv_feats(s, i, v["base"], a["text"], a) if USE_SV else [])); G.append(i)
            meta.append((i, a, d0 - hc.distance(r, hc.normalize(a["text"]))))
    return np.array(X), np.array(G), meta


def total_cer(s, accepted):
    """accepted: {utt id: [(prob, alt dict)]} -> micro CER after applying the edits."""
    e = n = 0
    out = {}
    for i, v in F["data"][s].items():
        ed = sorted(accepted.get(i, []), key=lambda t: -t[0])
        txt = rs.apply_regions(v["base"], [(a["i1"], a["i2"], a["alt"]) for _, a in ed]) if ed else v["base"]
        out[i] = txt
        r = hc.normalize(REFS[s][i]); e += hc.distance(r, hc.normalize(txt)); n += len(r)
    return 100.0 * e / n, out


def decide(meta, p, thr):
    acc = {}
    for (i, a, _), q in zip(meta, p):
        if q >= thr:
            acc.setdefault(i, []).append((q, a))
    return acc


Xt, Gt, Mt = rows("train"); Xe, Ge, Me = rows("eval")
yt = np.array([m[2] > 0 for m in Mt], dtype=int)
print("train edits %d (helpful %d, harmful %d) | eval edits %d" % (len(Mt), yt.sum(), sum(m[2] < 0 for m in Mt), len(Me)))
base_tr, _ = total_cer("train", {}); base_ev, _ = total_cer("eval", {})
print("base: train %.3f | eval %.3f" % (base_tr, base_ev))

MODELS = {
    "logreg_C0.1": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
    "logreg_C1": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
    "gbdt_d2": lambda: GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0),
    "gbdt_d3": lambda: GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0),
}
THR = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
ids = sorted(F["data"]["train"]); rng = np.random.RandomState(0)
best = None
for name, mk in MODELS.items():
    cvp = np.zeros(len(Mt)); n_rep = 3
    for rep in range(n_rep):  # repeated grouped 5-fold: every Train edit is scored by a model that never saw its utterance
        perm = rng.permutation(len(ids)); fold = {ids[j]: k % 5 for k, j in enumerate(perm)}
        fo = np.array([fold[g] for g in Gt])
        for f in range(5):
            m = mk().fit(Xt[fo != f], yt[fo != f])
            cvp[fo == f] += m.predict_proba(Xt[fo == f])[:, 1] / n_rep
    line = []
    for thr in THR:
        c, _ = total_cer("train", decide(Mt, cvp, thr))
        line.append("%.1f:%.3f" % (thr, c))
        if best is None or c < best[0] - 1e-9:
            best = (c, name, thr)
    print("%-12s train CV CER by threshold  %s" % (name, "  ".join(line)))
print("chosen on Train CV: %s thr=%.1f -> train CV %.3f (base %.3f)" % (best[1], best[2], best[0], base_tr))

if best[0] < base_tr - 1e-9:
    m = MODELS[best[1]]().fit(Xt, yt)
    pe = m.predict_proba(Xe)[:, 1]
    acc = decide(Me, pe, best[2])
    ev, out = total_cer("eval", acc)
    na = sum(len(v) for v in acc.values())
    good = sum(1 for (i, a, g), q in zip(Me, pe) if q >= best[2] and g > 0); bad = sum(1 for (i, a, g), q in zip(Me, pe) if q >= best[2] and g < 0)
    print("EVAL: %.3f -> %.3f  (edits accepted %d: helpful %d, harmful %d, neutral %d)" % (base_ev, ev, na, good, bad, na - good - bad))
    items = hc.load_split("eval")[0]
    tag = os.environ.get("TAG", "r4")
    hc.save_pred("hellcat_eval_%s.csv" % tag, [x["id"] for x in items], out)
    json.dump({"model": best[1], "threshold": best[2], "train_cv_cer": best[0], "train_base": base_tr, "eval_base": base_ev, "eval_cer": ev,
               "features": FEATS, "sensevoice": USE_SV, "feats_file": FEATS_FILE}, open(os.path.join(hc.OUT, "summary_%s.json" % tag), "w"), indent=1)
    for other in MODELS:  # diagnostic only, not used for selection
        mo = MODELS[other]().fit(Xt, yt); po = mo.predict_proba(Xe)[:, 1]
        print("   [diagnostic] %-12s eval by threshold " % other + "  ".join("%.1f:%.3f" % (t, total_cer("eval", decide(Me, po, t))[0]) for t in THR))
else:
    print("no gain on Train CV -> rescoring is NOT applied")
