import csv, sys, collections, numpy as np, soundfile as sf, os
sys.path.insert(0, os.environ.get("KDF_REPO", "kdf-challenge"))
from evaluation.metrics import eer
KDF = os.environ.get("KDF_DATA", "kdf")          # extracted kdf_eval_v1.zip
P = list(csv.DictReader(open(os.path.join(KDF, "protocol.csv"), encoding="utf-8")))

# 1) speakers: are the splits disjoint, and which Zeroth speakers did my extra training speech use?
spk = {s: {r["speaker"] for r in P if r["split"] == s} for s in ("train", "dev", "eval")}
print("speakers  train %d  dev %d  eval %d | train&eval %d  dev&eval %d  train&dev %d" % (
    len(spk["train"]), len(spk["dev"]), len(spk["eval"]), len(spk["train"] & spk["eval"]), len(spk["dev"] & spk["eval"]), len(spk["train"] & spk["dev"])))
zx = list(csv.DictReader(open("../results/extra_speech_lists/xreal_zx.csv", encoding="utf-8")))
zs = {r["speaker"][1:] for r in zx}
print("extra Zeroth speech (zx): %d files, %d speakers | not in KDF-train speakers: %d | in eval speakers: %d | in dev speakers: %d" % (
    len(zx), len(zs), len(zs - spk["train"]), len(zs & spk["eval"]), len(zs & spk["dev"])))

# 2) v3 eval scores: how the three classes are distributed and where the errors are
S = {r["utt_id"]: float(r["score"]) for r in csv.DictReader(open("../results/v3/scores_hellcat_v3.csv"))}
ev = [r for r in P if r["split"] == "eval"]
for g in ("real", "vocos", "bigvgan"):
    v = np.array([S[r["utt_id"]] for r in ev if r["generator"] == g])
    print("%-8s n=%d  score p1 %.2f  p10 %.2f  median %.2f  p90 %.2f  p99 %.2f" % (g, len(v), *np.percentile(v, [1, 10, 50, 90, 99])))
real = np.array([S[r["utt_id"]] for r in ev if r["generator"] == "real"]); big = np.array([S[r["utt_id"]] for r in ev if r["generator"] == "bigvgan"])
e, thr = eer(np.r_[np.zeros(len(real)), np.ones(len(big))], np.r_[real, big])
print("EER real vs bigvgan %.2f%% at threshold %.3f: real flagged %d/%d, bigvgan missed %d/%d" % (100 * e, thr, (real >= thr).sum(), len(real), (big < thr).sum(), len(big)))
by = collections.defaultdict(lambda: [0, 0, 0, 0])
for r in ev:
    if r["generator"] == "real": by[r["speaker"]][0] += 1; by[r["speaker"]][1] += S[r["utt_id"]] >= thr
    if r["generator"] == "bigvgan": by[r["speaker"]][2] += 1; by[r["speaker"]][3] += S[r["utt_id"]] < thr
print("per eval speaker (real flagged / n, bigvgan missed / n):", "  ".join("%s %d/%d %d/%d" % (k, v[1], v[0], v[3], v[2]) for k, v in sorted(by.items())))

# 3) shortcut audit without any model: can non-acoustic file statistics separate the classes?
def stats(path):
    x, _ = sf.read(path, dtype="int16")
    c = x[1600:-1600].astype(np.int64)
    inr = c[np.abs(c) < 1024]
    fill = len(np.unique(inr)) / 2047.0                       # 16-bit value usage: tells the gain applied after an earlier 16-bit save
    return fill, float(np.sqrt((c.astype(float) ** 2).mean())), float(np.abs(c).max())
for split in ("dev", "eval"):
    rows = [r for r in P if r["split"] == split]
    F = {g: np.array([stats(os.path.join(KDF, r["path"])) for r in rows if r["generator"] == g]) for g in sorted({r["generator"] for r in rows})}
    for g in F:
        if g == "real": continue
        y = np.r_[np.zeros(len(F["real"])), np.ones(len(F[g]))]
        out = []
        for j, name in enumerate(("value-usage", "rms", "peak")):
            s = np.r_[F["real"][:, j], F[g][:, j]]
            out.append("%s %.1f%%" % (name, 100 * min(eer(y, s)[0], eer(y, -s)[0])))
        print("shortcut audit %-4s real vs %-8s single-statistic EER: %s" % (split, g, "  ".join(out)))
