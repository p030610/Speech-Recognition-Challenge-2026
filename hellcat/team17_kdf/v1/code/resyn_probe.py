"""Hellcat / KDF (dev only): generation-loss features.

Idea: a recording that has never been through a neural vocoder loses a lot the first time it is resynthesised,
and much less the second time. A file that is already a vocoder output loses little both times.
For a test file x and a resynthesiser V:  d1 = D(x, V(x)),  d2 = D(V(x), V(V(x))),  feature = d1, d2, log(d1/d2).
The ratio is taken within the file, so it does not depend on the speaker or the recording channel.

Resynthesisers V (public, none is BigVGAN): Vocos mel 24 kHz, SpeechT5 HiFi-GAN 16 kHz, EnCodec 24 kHz.
Classifier: gradient boosting. Tested on generators that are neither a resynthesiser nor in the classifier's training set,
on KDF dev and on the unseen-corpus check set (ood_ko). Eval files are not read here.

  python resyn_probe.py feats      # compute and cache features (GPU)
  python resyn_probe.py dev        # experiments
"""
import os, sys, json, random
import numpy as np
import torch

ROOT = os.environ.get("KDF_ROOT", "/workspace/kdf")
sys.path.insert(0, os.path.join(ROOT, "kdf-challenge"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_wav, align_to
from evaluation.metrics import eer
from train_det import files, xfiles, all_gens, DATA
import make_fakes_ext as mf

EDGE = 1600
CACHE = os.path.join(ROOT, "resyn_cache.npz")
BANDS = [(0, 2000), (2000, 4000), (4000, 6000), (6000, 8001)]
F = np.fft.rfftfreq(512, 1 / 16000)


def g_vocos_mel():
    from vocos import Vocos
    m = Vocos.from_pretrained("charactr/vocos-mel-24khz").to("cuda").eval()

    def run(x):
        t = torch.from_numpy(mf.rs(x, 16000, 24000))[None].to("cuda")
        with torch.inference_mode():
            y = m(t)
        return mf.rs(y.squeeze().float().cpu().numpy(), 24000, 16000)
    return run


def logspec(x):
    n = 1 + (len(x) - 512) // 128
    idx = np.arange(512)[None] + 128 * np.arange(n)[:, None]
    return np.log(np.abs(np.fft.rfft(x[idx] * np.hanning(512), axis=1)) + 1e-4)


def dist(a, b):
    """Mean absolute log-spectrum difference in four bands + overall, and the waveform residual level in dB."""
    b, _ = align_to(np.asarray(b, np.float32), a)
    n = min(len(a), len(b))
    a, b = a[EDGE:n - EDGE], b[EDGE:n - EDGE]
    D = np.abs(logspec(a) - logspec(b))
    out = [float(D[:, (F >= lo) & (F < hi)].mean()) for lo, hi in BANDS] + [float(D.mean())]
    g = float((a * b).sum() / ((b * b).sum() + 1e-9))
    out.append(float(10 * np.log10(((a - g * b) ** 2).mean() / ((a ** 2).mean() + 1e-12) + 1e-9)))
    return np.array(out)


def feats_for(paths, runs):
    X = []
    for p in paths:
        x = load_wav(p)
        row = []
        for run in runs:
            y1 = np.asarray(run(x), np.float32)
            y2 = np.asarray(run(y1[:len(x)] if len(y1) >= len(x) else np.pad(y1, (0, len(x) - len(y1)))), np.float32)
            d1, d2 = dist(x, y1), dist(y1[:len(x)] if len(y1) >= len(x) else np.pad(y1, (0, len(x) - len(y1))), y2)
            row += list(d1) + list(d2) + list(np.log(d1[:5] / (d2[:5] + 1e-6))) + [d1[5] - d2[5]]
        X.append(row)
    return np.array(X, np.float32)


def compute():
    gens = all_gens()
    rnd = random.Random(0)
    runs = [g_vocos_mel(), mf.GENS["hifigan_t5"](), mf.GENS["encodec_24"]()]
    Z = {}
    tr, dv = files("train", gens), files("dev", gens)
    orr, ofk = xfiles("ood_ko", gens)
    idx_tr = rnd.sample(range(len(tr["real"])), 400)
    idx_dv = rnd.sample(range(len(dv["real"])), 200)
    plan = [("train/real", [tr["real"][i] for i in idx_tr]), ("dev/real", [dv["real"][i] for i in idx_dv]), ("ood/real", orr[:200])]
    for g in gens:
        plan.append(("train/" + g, [tr[g][i] for i in idx_tr[:100]]))
        plan.append(("dev/" + g, [dv[g][i] for i in idx_dv[:100]]))
        if g in ofk:
            plan.append(("ood/" + g, [f for f, _ in ofk[g][:60]]))
    for name, paths in plan:
        Z[name] = feats_for(paths, runs)
        print("features", name, Z[name].shape, flush=True)
        np.savez(CACHE, **Z)


def E(sr, sf):
    return 100 * eer(np.r_[np.zeros(len(sr)), np.ones(len(sf))], np.r_[sr, sf])[0]


def dev():
    from sklearn.ensemble import HistGradientBoostingClassifier
    Z, gens = dict(np.load(CACHE)), all_gens()
    RES = ("vocos", "hifigan_t5", "encodec_24")
    HOLD = {
        "codecs DAC/Mimi/SNAC": lambda g: g.startswith(("dac", "mimi", "snac")),
        "mel vocoders HiFi-GAN(sb)/UnivNet": lambda g: g.startswith(("sb_hifigan", "univnet")),
        "everything except the three resynthesisers": lambda g: g not in RES,
    }
    for hname, hold in HOLD.items():
        tr = [g for g in gens if not hold(g)]
        he = [g for g in gens if hold(g)]
        Xr = Z["train/real"]
        Xf = np.concatenate([Z["train/" + g] for g in tr])
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_depth=4, l2_regularization=1.0, random_state=0)
        clf.fit(np.concatenate([Xr, Xf]), np.r_[np.zeros(len(Xr)), np.ones(len(Xf))],
                sample_weight=np.r_[np.full(len(Xr), len(Xf) / len(Xr)), np.ones(len(Xf))])
        f = clf.decision_function
        for dom in ("dev", "ood"):
            sr = f(Z[dom + "/real"])
            res = {g: E(sr, f(Z["%s/%s" % (dom, g)])) for g in gens if "%s/%s" % (dom, g) in Z}
            print("=== hold out %-44s %-3s | held-out mean %6.2f | trained-on mean %5.2f | held-out: %s ===" % (
                hname, dom, np.mean([res[g] for g in he if g in res]), np.mean([res[g] for g in tr if g in res]),
                "  ".join("%s %.2f" % (g, res[g]) for g in he if g in res)), flush=True)
    # which single features separate real from fake regardless of generator? (dev, all generators pooled)
    names = []
    for r in ("vocos", "hifigan", "encodec"):
        for part in ("d1", "d2"):
            names += ["%s.%s.%s" % (r, part, b) for b in ("0-2k", "2-4k", "4-6k", "6-8k", "all", "resid_dB")]
        names += ["%s.logratio.%s" % (r, b) for b in ("0-2k", "2-4k", "4-6k", "6-8k", "all")] + ["%s.resid_diff" % r]
    sr = Z["dev/real"]
    print("\nsingle-feature dev EER%, mean over all generators (lower = more useful on its own), best 12:")
    rows = []
    for j, n in enumerate(names):
        e = np.mean([min(E(sr[:, j], Z["dev/" + g][:, j]), E(-sr[:, j], -Z["dev/" + g][:, j])) for g in gens])
        rows.append((e, n))
    for e, n in sorted(rows)[:12]:
        print("   %-26s %.2f" % (n, e))


if __name__ == "__main__":
    compute() if sys.argv[1] == "feats" else dev()
