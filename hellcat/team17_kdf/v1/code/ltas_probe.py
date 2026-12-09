"""Hellcat / KDF (dev only): is the long-term average spectrum near the band edge a generator-independent cue?

Every generator that does not run at 16 kHz is fed through 16 kHz -> its rate -> model -> 16 kHz, and each resampling step
attenuates the top of the band. Feature: log long-term average spectrum (LTAS, n_fft 1024), level-normalised.
Classifier: logistic regression, trained on the train split with some generators left out, tested on dev.
Eval files are not read here.
"""
import os, sys, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor

ROOT = os.environ.get("KDF_ROOT", "/workspace/kdf")
sys.path.insert(0, os.path.join(ROOT, "kdf-challenge"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_wav
from evaluation.metrics import eer
from train_det import files, DATA

NFFT, HOP, EDGE = 1024, 256, 1600


def ltas(path):
    x = load_wav(path)
    x = x[EDGE:-EDGE] if len(x) > 4 * EDGE else x
    n = 1 + (len(x) - NFFT) // HOP
    idx = np.arange(NFFT)[None] + HOP * np.arange(n)[:, None]
    S = np.abs(np.fft.rfft(x[idx] * np.hanning(NFFT), axis=1)) ** 2
    return (10 * np.log10(S.mean(0) + 1e-12)).astype(np.float32)   # 513 bins, 15.6 Hz apart


def feats(paths):
    with ProcessPoolExecutor(48) as ex:
        return np.stack(list(ex.map(ltas, paths, chunksize=32)))


def main():
    gens = ["vocos"] + sorted(d for d in os.listdir(os.path.join(DATA, "ext")) if os.path.isdir(os.path.join(DATA, "ext", d)))
    cache = os.path.join(ROOT, "ltas_cache.npz")
    if os.path.exists(cache):
        Z = dict(np.load(cache))
    else:
        Z = {}
        for split in ("train", "dev"):
            for g, ps in files(split, gens).items():
                Z["%s/%s" % (split, g)] = feats(ps)
                print("features", split, g, Z["%s/%s" % (split, g)].shape, flush=True)
        np.savez(cache, **Z)

    f = np.fft.rfftfreq(NFFT, 1 / 16000)
    print("\nmean LTAS level (dB, relative to the 5-7 kHz band of the same file), train split:")
    ref = (f >= 5000) & (f < 7000)
    bands = [(7000, 7300), (7300, 7500), (7500, 7700), (7700, 7850), (7850, 8001)]
    print("%-16s" % "generator" + "".join("%12s" % ("%d-%d" % b) for b in bands))
    for g in ["real"] + gens:
        X = Z["train/" + g]
        rel = [float((X[:, (f >= lo) & (f < hi)].mean(1) - X[:, ref].mean(1)).mean()) for lo, hi in bands]
        print("%-16s" % g + "".join("%12.1f" % v for v in rel))

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    def norm(X, sel):
        X = X[:, sel]
        return X - X.mean(1, keepdims=True)

    def run(name, train_gens, sel):
        Xtr = np.concatenate([norm(Z["train/real"], sel)] + [norm(Z["train/" + g], sel) for g in train_gens])
        ytr = np.r_[np.zeros(len(Z["train/real"])), np.ones(len(Xtr) - len(Z["train/real"]))]
        w = np.r_[np.full(len(Z["train/real"]), len(train_gens)), np.ones(len(Xtr) - len(Z["train/real"]))]
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
        clf.fit(Xtr, ytr, logisticregression__sample_weight=w)
        sr = clf.decision_function(norm(Z["dev/real"], sel))
        res = {}
        for g in gens:
            sf = clf.decision_function(norm(Z["dev/" + g], sel))
            res[g] = 100 * eer(np.r_[np.zeros(len(sr)), np.ones(len(sf))], np.r_[sr, sf])[0]
        held = [g for g in gens if g not in train_gens]
        print("=== %s | held-out mean %.2f | seen mean %.2f ===" % (name, np.mean([res[g] for g in held]) if held else float("nan"),
                                                                    np.mean([res[g] for g in train_gens])))
        print("    held-out: " + "  ".join("%s %.2f" % (g, res[g]) for g in held))
        print("    seen    : " + "  ".join("%s %.2f" % (g, res[g]) for g in train_gens))
        return res

    full = f >= 0
    top = f >= 5000
    for label, sel in (("full band", full), ("5-8 kHz only", top)):
        print("\n--- LTAS features:", label)
        run("train on vocos only", ["vocos"], sel)
        run("leave out DAC and Mimi", [g for g in gens if not g.startswith(("dac", "mimi"))], sel)
        run("leave out the 22.05 kHz generators", [g for g in gens if g not in ("sb_hifigan_22", "sb_hifigan_lj")], sel)
        run("leave out all HiFi-GAN and UnivNet", [g for g in gens if not g.startswith(("hifigan", "sb_hifigan", "univnet"))], sel)


if __name__ == "__main__":
    main()
