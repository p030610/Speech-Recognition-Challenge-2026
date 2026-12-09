"""Hellcat / KDF v2: fine-tune a self-supervised speech model as a generated-speech detector.

Human : x/real/<set> (challenge TRAIN samples, more utterances of the Zeroth TRAIN speakers, LibriSpeech, KSS)
Fake  : x/fake/<gen>/<set> (public codec / vocoder copies of those clips) and x/tts/<system>/*.wav (public TTS systems);
        with --kdf_gens also the challenge generators' TRAIN files (proc/<system>/c0/train), minus --holdout.
Dev   : the challenge DEV grid (protocol.csv, split dev). The eval split and FLEURS are never read here.

  python train_v2.py --tag base_wavlm --model microsoft/wavlm-large                       # no challenge generator at all
  python train_v2.py --tag f_wo_qwen --kdf_gens knnvc openvoice_v2 xtts_v2 mms_tts_kor    # leave-one-out fold
"""
import argparse, csv, json, os, random, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from det import EDGE, Det, load, score
from logo import eer

D = os.environ.get("KDF_DATA", r"hellcat_data\t17v2\work\kdf_data")
X = os.environ.get("KDF_X", r"hellcat_data\t17v2\x")
RUNS = os.environ.get("KDF_RUNS", r"hellcat_data\t17v2\runs")
SR = 16000


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def mulaw(x, a_law=False):
    """8 kHz G.711 round trip (label-preserving channel), numpy in/out at 16 kHz."""
    from scipy.signal import resample_poly
    y = np.clip(resample_poly(x.astype(np.float64), 1, 2), -1, 1)
    if a_law:
        A = 87.6
        ab = np.abs(y)
        c = np.where(ab < 1 / A, A * ab / (1 + np.log(A)), (1 + np.log(np.maximum(A * ab, 1e-9))) / (1 + np.log(A)))
        q = np.round(c * 127) / 127
        d = np.sign(y) * np.where(q < 1 / (1 + np.log(A)), q * (1 + np.log(A)) / A, np.exp(q * (1 + np.log(A)) - 1) / A)
    else:
        mu = 255.0
        c = np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu)
        q = np.round((c + 1) / 2 * 255) / 255 * 2 - 1
        d = np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu
    return resample_poly(d, 2, 1).astype(np.float32)[: len(x)]


def channel(x, rng):
    """Label-preserving distortions, applied to human and generated clips with the same probabilities."""
    from scipy.signal import butter, lfilter, resample_poly
    r = rng.random()
    if r < 0.10:
        x = mulaw(x, a_law=rng.random() < 0.5)
    elif r < 0.18:
        f = rng.choice([8000, 11025, 12000])            # band limit by resampling
        x = resample_poly(resample_poly(x.astype(np.float64), int(f), SR), SR, int(f)).astype(np.float32)[: len(x)]
    elif r < 0.30:
        b, a_ = butter(1, rng.uniform(1500, 6000) / (SR / 2), "low" if rng.random() < 0.5 else "high")   # gentle tilt
        x = (x + rng.uniform(-0.7, 0.7) * lfilter(b, a_, x)).astype(np.float32)
    if rng.random() < 0.25:
        x = x + rng.normal(0, 10 ** (rng.uniform(-60, -35) / 20), len(x)).astype(np.float32) * float(np.sqrt(np.mean(x ** 2)) / 0.07)
    if rng.random() < 0.15:
        x = np.round(x * 32767 / rng.choice([2, 4, 8])) * rng.choice([2, 4, 8]) / 32767     # coarser quantisation
    return x.astype(np.float32)


def build(a):
    """Returns reals [(path, id)], fakes {group: [(path, real path or None)]}."""
    reals, fakes = [], {}
    rp = {}
    for s in a.sets:
        for r in rd(os.path.join(X, s + ".csv")):
            p = os.path.join(X, "real", s, r["id"] + ".wav")
            reals.append(p)
            rp[(s, r["id"])] = p
    for g in sorted(os.listdir(os.path.join(X, "fake"))) if os.path.isdir(os.path.join(X, "fake")) else []:
        if g in a.drop_gens:
            continue
        for s in a.sets:
            d = os.path.join(X, "fake", g, s)
            if os.path.isdir(d):
                fakes.setdefault("x:" + g, []).extend((os.path.join(d, f), rp.get((s, f[:-4]))) for f in os.listdir(d) if (s, f[:-4]) in rp)
    td = os.path.join(X, "tts")
    for g in sorted(os.listdir(td)) if os.path.isdir(td) else []:
        if g in a.drop_gens:
            continue
        fs = [os.path.join(td, g, f) for f in os.listdir(os.path.join(td, g)) if f.endswith(".wav")]
        if fs:
            fakes["t:" + g] = [(f, None) for f in fs]
    if a.kdf_gens:
        P = [r for r in rd(os.path.join(D, "protocol.csv")) if r["split"] == "train" and r["rendering"] == "c0"]
        keep = None
        if a.spk_seed:
            spk = sorted({r["speaker"] for r in P})
            keep = set(np.random.default_rng(a.spk_seed).choice(spk, int(round(0.8 * len(spk))), replace=False))
        for g in a.kdf_gens:
            assert g not in a.holdout
            fakes["k:" + g] = [(os.path.join(D, r["path"]), None) for r in P if r["system"] == g and (keep is None or r["speaker"] in keep)]
    return reals, fakes


def dev_report(model, a, say):
    P = [r for r in rd(os.path.join(D, "protocol.csv")) if r["split"] == "dev"]
    s = score(model, [os.path.join(D, r["path"]) for r in P])
    cell = {}
    for v, r in zip(s, P):
        cell.setdefault((r["system"], r["rendering"]), []).append(float(v))
    h = np.array(cell[("human", "c0")])
    tau = float(np.quantile(h, 0.99))
    res = {"real_mean": float(h.mean()), "real_std": float(h.std()), "tau99": tau}
    parts = []
    for k in sorted(cell):
        if k == ("human", "c0"):
            continue
        v = np.array(cell[k])
        if k[0] == "human":
            res["fa_%s" % k[1]] = 100 * float((v >= tau).mean())
            parts.append("FA[%s] %.0f" % (k[1], res["fa_%s" % k[1]]))
        elif k[1] == "c0":
            e = 100 * eer(np.r_[np.zeros(len(h)), np.ones(len(v))], np.r_[h, v])[0]
            res["eer_" + k[0]], res["hit_" + k[0]] = e, 100 * float((v >= tau).mean())
            parts.append("%s EER %.1f hit %.0f" % (k[0], e, res["hit_" + k[0]]))
    say("   dev: " + " | ".join(parts))
    return res, dict(zip([r["utt_id"] for r in P], [float(v) for v in s]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="microsoft/wavlm-large")
    ap.add_argument("--sets", nargs="+", default=["kt", "zx", "libri", "kss"])
    ap.add_argument("--drop_gens", nargs="*", default=[])
    ap.add_argument("--kdf_gens", nargs="*", default=[])
    ap.add_argument("--holdout", nargs="*", default=[])
    ap.add_argument("--spk_seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--aug", type=float, default=0.6, help="probability that a clip gets the channel distortions")
    ap.add_argument("--kdf_share", type=float, default=0.4, help="share of fake draws taken from the challenge generators")
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="start from this checkpoint")
    a = ap.parse_args()
    out = os.path.join(RUNS, a.tag)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "train.log"), "a", encoding="utf-8")

    def say(*s):
        line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in s)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    reals, fakes = build(a)
    say("args", json.dumps(vars(a)))
    say("human clips %d | fake groups: %s" % (len(reals), ", ".join("%s %d" % (k, len(v)) for k, v in fakes.items())))
    xg = [k for k in fakes if not k.startswith("k:")]
    kg = [k for k in fakes if k.startswith("k:")]
    cache = {}

    def get(p):
        if p not in cache:
            cache[p] = load(p)
        x = cache[p]
        return channel(x, rng) if rng.random() < a.aug else x

    def batch():
        xs, ys = [], []
        for _ in range(a.bs // 2):
            grp = random.choice(kg) if (kg and random.random() < a.kdf_share) or not xg else random.choice(xg)
            fp, rp = random.choice(fakes[grp])
            st = rng.bit_generator.state
            xs.append(get(fp))
            if rp is not None:
                rng.bit_generator.state = st      # the paired human clip gets the same distortion draw
            xs.append(get(rp if rp is not None else random.choice(reals)))
            ys += [1.0, 0.0]
        n = min(len(x) for x in xs)
        return torch.from_numpy(np.stack([x[:n] for x in xs])), torch.tensor(ys)

    model = Det(a.model).cuda()
    if a.init:
        say("init", a.init, model.load_state_dict(torch.load(a.init, map_location="cuda")))
    opt = torch.optim.AdamW([{"params": model.ssl.parameters(), "lr": a.lr},
                             {"params": list(model.head.parameters()) + [model.w], "lr": a.head_lr}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.1 * a.steps), max(0.0, (a.steps - s) / (0.9 * a.steps))))
    scaler = torch.amp.GradScaler("cuda")
    lossf = torch.nn.BCEWithLogitsLoss()
    hist, t0, tot = [], time.time(), 0.0
    model.train()
    for step in range(1, a.steps + 1):
        x, y = batch()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = lossf(model(x.cuda()).float(), y.cuda())
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        tot += loss.item()
        if step % 100 == 0:
            el = time.time() - t0
            say("step %d/%d (%.0f%%) | loss %.4f | %.1f it/s | left %.0f min | gpu %.1f GB" % (
                step, a.steps, 100 * step / a.steps, tot / 100, step / el, (a.steps - step) * el / step / 60, torch.cuda.max_memory_allocated() / 2 ** 30))
            tot = 0.0
        if step % a.eval_every == 0 or step == a.steps:
            res, sc = dev_report(model, a, say)
            model.train()
            hist.append({"step": step, **res})
            json.dump({"args": vars(a), "hist": hist}, open(os.path.join(out, "summary.json"), "w"), indent=1)
            json.dump(sc, open(os.path.join(out, "dev_scores.json"), "w"))
    torch.save(model.state_dict(), os.path.join(out, "model.pt"))
    say("EXIT finished", out)


if __name__ == "__main__":
    main()
