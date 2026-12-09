"""Hellcat / KDF: spectral branch. Long-term spectrum statistics + a linear or boosted classifier.

Why: generators that do not run at 16 kHz go through two rate conversions, which thin out the top of the band, and
neural resynthesis also changes the noise floor. These cues do not depend on which generator made the file.

  python spec_branch.py dev                 # dev-only experiments with generators left out (+ fusion with dumped SSL scores)
  python spec_branch.py fit lr all3         # train on all generators, write dev/eval scores (eval: audio only, no labels)
"""
import os, sys, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor

ROOT = os.environ.get("KDF_ROOT", "/workspace/kdf")
sys.path.insert(0, os.path.join(ROOT, "kdf-challenge"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_wav, read_csv
from evaluation.metrics import eer
from train_det import files, DATA

NFFT, HOP, EDGE = 1024, 256, 1600
F = np.fft.rfftfreq(NFFT, 1 / 16000)
MID = (F >= 1000) & (F < 7000)
NATIVE16 = ("griffinlim", "hifigan_t5", "sb_hifigan_16")


def stats(path):
    x = load_wav(path)
    x = x[EDGE:-EDGE] if len(x) > 4 * EDGE else x
    n = 1 + (len(x) - NFFT) // HOP
    idx = np.arange(NFFT)[None] + HOP * np.arange(n)[:, None]
    L = 10 * np.log10(np.abs(np.fft.rfft(x[idx] * np.hanning(NFFT), axis=1)) ** 2 + 1e-12)   # frames x 513, dB
    a = 10 * np.log10((10 ** (L / 10)).mean(0))     # long-term average spectrum (power mean)
    b = L.mean(0)                                   # mean of the log spectrum
    c = np.percentile(L, 10, axis=0)                # quiet frames: noise floor shape
    return np.concatenate([v - v[MID].mean() for v in (a, b, c)]).astype(np.float32)


def feats(paths):
    with ProcessPoolExecutor(48) as ex:
        return np.stack(list(ex.map(stats, paths, chunksize=32)))


def gens_all():
    return ["vocos"] + sorted(d for d in os.listdir(os.path.join(DATA, "ext")) if os.path.isdir(os.path.join(DATA, "ext", d)))


def load_feats():
    cache = os.path.join(ROOT, "spec_cache.npz")
    if os.path.exists(cache):
        return dict(np.load(cache))
    Z = {}
    for split in ("train", "dev"):
        for g, ps in files(split, gens_all()).items():
            Z["%s/%s" % (split, g)] = feats(ps)
    np.savez(cache, **Z)
    return Z


def make(kind):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.ensemble import HistGradientBoostingClassifier
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=4000))
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=0)


def fit(Z, train_gens, kind, cols):
    Xr = Z["train/real"][:, cols]
    Xf = np.concatenate([Z["train/" + g][:, cols] for g in train_gens])
    X, y = np.concatenate([Xr, Xf]), np.r_[np.zeros(len(Xr)), np.ones(len(Xf))]
    w = np.r_[np.full(len(Xr), len(train_gens)), np.ones(len(Xf))]   # real and fake classes weigh the same
    clf = make(kind)
    if kind == "lr":
        clf.fit(X, y, logisticregression__sample_weight=w)
    else:
        clf.fit(X, y, sample_weight=w)
    return clf, (lambda A: clf.decision_function(A[:, cols]))


def E(sr, sf):
    return 100 * eer(np.r_[np.zeros(len(sr)), np.ones(len(sf))], np.r_[sr, sf])[0]


COLS = {"ltas": np.arange(513), "all3": np.arange(1539)}
HOLD = {
    "A no DAC/Mimi": lambda g: g.startswith(("dac", "mimi")),
    "B no 22.05k": lambda g: g in ("sb_hifigan_22", "sb_hifigan_lj"),
    "C no resampled mel vocoders": lambda g: g in ("vocos", "sb_hifigan_22", "sb_hifigan_lj", "univnet"),
}
RULES = (("ssl only", lambda a, b: a), ("spec only", lambda a, b: b), ("sum", lambda a, b: a + b),
         ("max", lambda a, b: np.maximum(a, b)), ("sum of positive parts", lambda a, b: np.maximum(a, 0) + np.maximum(b, 0)))


def dev():
    Z, gens = load_feats(), gens_all()
    keep = {}
    for hname, hold in HOLD.items():
        tr = [g for g in gens if not hold(g)]
        he = [g for g in gens if hold(g)]
        for kind in ("lr", "gb"):
            for cname, cols in COLS.items():
                _, f = fit(Z, tr, kind, cols)
                sr = f(Z["dev/real"])
                res = {g: E(sr, f(Z["dev/" + g])) for g in gens}
                print("=== %-28s %-3s %-5s | held-out mean %6.2f | seen mean %5.2f | held-out: %s ===" % (
                    hname, kind, cname, np.mean([res[g] for g in he]), np.mean([res[g] for g in tr]),
                    "  ".join("%s %.2f" % (g, res[g]) for g in he)), flush=True)
                keep[(hname, kind, cname)] = {g: (f(Z["dev/" + g]) - sr.mean()) / sr.std() for g in ["real"] + gens}
    # fusion with the self-supervised ensemble trained without DAC/Mimi (dumped by score_det.py --dump)
    dump = os.path.join(ROOT, "dev_ssl_logo_codec.npz")
    if os.path.exists(dump):
        S = dict(np.load(dump))
        he = [g for g in gens if g.startswith(("dac", "mimi"))]
        print("\nfusion on dev, generators DAC/Mimi unseen by both branches (EER %):")
        for kind in ("lr", "gb"):
            for cname in COLS:
                P = keep[("A no DAC/Mimi", kind, cname)]
                for rule, fn in RULES:
                    sr = fn(S["real"], P["real"])
                    res = {g: E(sr, fn(S[g], P[g])) for g in gens}
                    print("  %-3s %-5s %-22s held-out mean %5.2f (%s) | 16k-native: %s | other seen mean %.2f" % (
                        kind, cname, rule, np.mean([res[g] for g in he]), "  ".join("%s %.2f" % (g, res[g]) for g in he),
                        "  ".join("%s %.2f" % (g, res[g]) for g in NATIVE16),
                        np.mean([res[g] for g in gens if g not in he and g not in NATIVE16])), flush=True)


def fit_all(kind, cname):
    Z, gens = load_feats(), gens_all()
    _, f = fit(Z, gens, kind, COLS[cname])
    sr = f(Z["dev/real"])
    out = {"kind": kind, "features": cname, "dev_real_mean": float(sr.mean()), "dev_real_std": float(sr.std()),
           "dev_eer": {g: E(sr, f(Z["dev/" + g])) for g in gens}}
    rows = [r for r in read_csv(os.path.join(DATA, "protocol.csv")) if r["split"] == "eval"]
    Xe = feats([os.path.join(DATA, r["path"].replace("\\", "/")) for r in rows])   # audio only
    z = (f(Xe) - sr.mean()) / sr.std()
    np.savez(os.path.join(ROOT, "spec_eval_z.npz"), ids=np.array([r["utt_id"] for r in rows]), z=z)
    np.savez(os.path.join(ROOT, "spec_dev_z.npz"), **{g: (f(Z["dev/" + g]) - sr.mean()) / sr.std() for g in ["real"] + gens})
    json.dump(out, open(os.path.join(ROOT, "spec_fit.json"), "w"), indent=1)
    print("=== spectral branch (%s, %s) fitted on all generators; dev EER%%: %s ===" % (
        kind, cname, "  ".join("%s %.2f" % kv for kv in out["dev_eer"].items())))


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        dev()
    else:
        fit_all(sys.argv[2], sys.argv[3])
