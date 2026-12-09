"""Hellcat / KDF: fine-tune a self-supervised speech model as a spoof detector.

Train: bona fide vs resynthesised copies. Sources: the KDF train split, plus optional extra public speech (--xsets,
see prep_xreal.py) with copies made by make_fakes_ext.py.
Dev  : EER per generator on the KDF dev split (organizers' eer). Generators in --holdout are not trained on.
       With --ood, also reports how real speech from an unseen corpus scores (false-alarm check) and its EER.
Eval files are never read here.

  python train_det.py --tag wavlm_x1 --model microsoft/wavlm-large --xsets zx libri --ood ood_ko --paired --mix --aug
"""
import argparse, json, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn

ROOT = os.environ.get("KDF_ROOT", "/workspace/kdf")
sys.path.insert(0, os.path.join(ROOT, "kdf-challenge"))
from common import load_wav, read_csv
from evaluation.metrics import eer

DATA = os.path.join(ROOT, "data")
CROP = 64000  # 4 s
EDGE = 1600   # 0.1 s dropped at both ends of every file (real and fake alike): edges carry fades and alignment padding


def load(p):
    x = load_wav(p)
    return x[EDGE:-EDGE] if len(x) > 4 * EDGE else x


class Det(nn.Module):
    def __init__(self, name):
        super().__init__()
        from transformers import AutoModel
        self.ssl = AutoModel.from_pretrained(name)
        self.ssl.config.apply_spec_augment = False
        n, h = self.ssl.config.num_hidden_layers + 1, self.ssl.config.hidden_size
        self.w = nn.Parameter(torch.zeros(n))
        self.head = nn.Sequential(nn.Linear(2 * h, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 1))

    def forward(self, x):
        x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-7)
        hs = torch.stack(self.ssl(x, output_hidden_states=True).hidden_states)  # L, B, T, H
        h = (self.w.softmax(0)[:, None, None, None] * hs).sum(0)
        return self.head(torch.cat([h.mean(1), h.std(1)], -1).float()).squeeze(-1)


def all_gens():
    return ["vocos"] + sorted(d for d in os.listdir(os.path.join(DATA, "ext")) if os.path.isdir(os.path.join(DATA, "ext", d)))


def files(split, gens):
    """{generator: [paths]} for one KDF split, every list in the same utterance order as out['real']."""
    P = [r for r in read_csv(os.path.join(DATA, "protocol.csv")) if r["split"] == split]
    out = {"real": [os.path.join(DATA, r["path"].replace("\\", "/")) for r in P if r["generator"] == "real"]}
    ids = [r["utt_id"] for r in P if r["generator"] == "real"]
    for g in gens:
        if g == "vocos":
            src = {r["source_utt"]: os.path.join(DATA, r["path"].replace("\\", "/")) for r in P if r["generator"] == "vocos"}
            out[g] = [src[i] for i in ids]
        else:
            fs = [os.path.join(DATA, "ext", g, split, "%s_%s.wav" % (g, i)) for i in ids]
            fs = [f for f in fs if os.path.exists(f)]
            if fs:
                out[g] = fs
    return out


def xfiles(name, gens):
    """Extra corpus `name`: (real paths, {generator: [(fake path, real path)]})."""
    rows = read_csv(os.path.join(DATA, "xreal", name + ".csv"))
    real = [os.path.join(DATA, r["path"]) for r in rows]
    fake = {}
    for g in gens:
        lst = []
        for r, rp in zip(rows, real):
            fp = os.path.join(DATA, "xfake", g, name, "%s_%s.wav" % (g, r["utt_id"]))
            if os.path.exists(fp):
                lst.append((fp, rp))
        if lst:
            fake[g] = lst
    return real, fake


def crop(x, rnd):
    if len(x) < CROP:
        x = np.tile(x, CROP // len(x) + 1)
    s = rnd.randint(0, len(x) - CROP)
    return x[s:s + CROP]


# Generators that keep the waveform sample-aligned with the source (codecs). For these, a weaker fake can be made by
# moving only part of the way from the real waveform to the resynthesised one: real + beta * (fake - real).
MIXABLE = ("encodec", "dac", "mimi", "snac", "vocos_enc")


def pair_crop(xr, xf, rnd):
    """The same time span from a real file and its resynthesised copy."""
    n = min(len(xr), len(xf))
    xr, xf = xr[:n], xf[:n]
    if n < CROP:
        k = CROP // n + 1
        xr, xf = np.tile(xr, k), np.tile(xf, k)
    s = rnd.randint(0, len(xr) - CROP)
    return xr[s:s + CROP], xf[s:s + CROP]


def channel(rnd):
    """A random recording-channel change (smooth EQ up to +-8 dB, optional mild band limit, low-level coloured noise).
    Returned as a function so that the same change is applied to a real crop and to its resynthesised copy."""
    nf = CROP // 2 + 1
    knots = np.array([rnd.uniform(-8, 8) for _ in range(7)])
    eq = 10 ** (np.interp(np.linspace(0, 6, nf), np.arange(7), knots) / 20)
    if rnd.random() < 0.3:  # band limit somewhere between 5.5 and 8 kHz
        fc = rnd.uniform(5500, 8000)
        f = np.linspace(0, 8000, nf)
        eq = eq / np.sqrt(1 + (f / fc) ** (2 * rnd.choice([4, 8, 12])))
    snr = rnd.uniform(25, 50) if rnd.random() < 0.5 else None
    tilt = rnd.uniform(-1.5, 0.5)
    seed = rnd.randrange(1 << 30)

    def apply(x):
        y = np.fft.irfft(np.fft.rfft(x) * eq, n=len(x))
        if snr is not None:
            g = np.random.RandomState(seed)
            n = np.fft.irfft(np.fft.rfft(g.randn(len(x))) * (np.arange(1, nf + 1) ** (tilt / 2)), n=len(x))
            y = y + n * (np.sqrt((y ** 2).mean() + 1e-12) / (np.sqrt((n ** 2).mean()) + 1e-12)) * 10 ** (-snr / 20)
        return y.astype(np.float32)
    return apply


@torch.no_grad()
def score(model, paths):
    model.eval()
    out = []
    for p in paths:
        x = torch.from_numpy(load(p))[None].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(float(model(x)))
    return np.array(out)


def E(sr, sf):
    return 100 * eer(np.r_[np.zeros(len(sr)), np.ones(len(sf))], np.r_[sr, sf])[0]


def dev_report(model, dev, log):
    sr = score(model, dev["real"])
    res = {g: E(sr, score(model, dev[g])) for g in dev if g != "real"}
    log("  dev EER%  " + "  ".join("%s %.2f" % (g, v) for g, v in res.items()))
    return res, sr


def ood_report(model, name, gens, sr_dev, log, sub=200):
    """Real speech of an unseen corpus: how far its scores sit above KDF dev real, and its EER against its own fakes."""
    real, fake = xfiles(name, gens)
    so = score(model, real)
    z = (so - sr_dev.mean()) / (sr_dev.std() + 1e-9)
    res = {g: E(so[:sub], score(model, [f for f, _ in fake[g][:sub]])) for g in fake}
    out = dict(z_median=float(np.median(z)), z_p90=float(np.percentile(z, 90)), share_z_gt2=float((z > 2).mean()),
               share_z_gt3=float((z > 3).mean()), eer=res, eer_mean=float(np.mean(list(res.values()))) if res else None)
    log("  OOD %s real: z median %.2f  p90 %.2f  z>2 %.1f%%  z>3 %.1f%% | EER%% vs own fakes: mean %s  %s" % (
        name, out["z_median"], out["z_p90"], 100 * out["share_z_gt2"], 100 * out["share_z_gt3"],
        "%.2f" % out["eer_mean"] if res else "-", "  ".join("%s %.2f" % kv for kv in res.items())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", default="facebook/wav2vec2-xls-r-300m")
    ap.add_argument("--holdout", nargs="*", default=[])
    ap.add_argument("--only", nargs="*", default=[], help="train on these generators only")
    ap.add_argument("--xsets", nargs="*", default=[], help="extra corpora for training (prep_xreal.py)")
    ap.add_argument("--ood", nargs="*", default=[], help="extra corpora used only for the dev-time false-alarm check")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--paired", action="store_true", help="each fake crop comes with the same span of its real source")
    ap.add_argument("--mix", action="store_true", help="for codec-type generators, sometimes use real + beta*(fake-real)")
    ap.add_argument("--aug", action="store_true", help="random channel change, identical for a real crop and its copy")
    a = ap.parse_args()
    out_dir = os.path.join(ROOT, "runs", a.tag)
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "log.txt"), "a", encoding="utf-8")
    t0 = time.time()

    def log(*s):
        line = "[%5.0fs] " % (time.time() - t0) + " ".join(str(v) for v in s)
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    gens = all_gens()
    tr_gens = [g for g in (a.only or gens) if g not in a.holdout]
    kdf, dev = files("train", tr_gens), files("dev", gens)
    reals = list(kdf["real"])
    fakes = {g: [(f, r) for f, r in zip(kdf[g], kdf["real"])] for g in kdf if g != "real"}
    for name in a.xsets:
        xr, xf = xfiles(name, tr_gens)
        reals += xr
        for g, lst in xf.items():
            fakes.setdefault(g, []).extend(lst)
    log("args", json.dumps(vars(a)))
    log("train real files: %d | fake pairs per generator: %s" % (len(reals), {g: len(v) for g, v in fakes.items()}))
    log("held-out (dev only):", [g for g in dev if g != "real" and g not in fakes])

    rnd = random.Random(a.seed)
    torch.manual_seed(a.seed)
    cache = {}

    def wav(p):
        if p not in cache:
            cache[p] = load(p)
        return cache[p]

    model = Det(a.model).cuda()
    head = [p for n, p in model.named_parameters() if not n.startswith("ssl.")]
    opt = torch.optim.AdamW([{"params": model.ssl.parameters(), "lr": a.lr}, {"params": head, "lr": 50 * a.lr}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, 50 * a.lr], total_steps=a.steps, pct_start=0.1)
    lossf = nn.BCEWithLogitsLoss()
    fake_gens = list(fakes)
    run_loss, hist = 0.0, []
    for step in range(1, a.steps + 1):
        model.train()
        xs, ys = [], []
        for k in range(a.bs // 2):
            g = rnd.choice(fake_gens)
            fp, rp = rnd.choice(fakes[g])
            if a.paired or a.mix:
                xr, xf = pair_crop(wav(rp), wav(fp), rnd)
                if a.mix and g.startswith(MIXABLE) and rnd.random() < 0.5:
                    xf = (xr + rnd.uniform(0.25, 1.0) * (xf - xr)).astype(np.float32)
                if not a.paired:
                    xr = crop(wav(rnd.choice(reals)), rnd)
            else:
                xr, xf = crop(wav(rnd.choice(reals)), rnd), crop(wav(fp), rnd)
            if a.aug and rnd.random() < 0.6:
                ch = channel(rnd)
                xr, xf = ch(xr), ch(xf)
            xs += [xr, xf]
            ys += [0.0, 1.0]
        x = torch.from_numpy(np.stack(xs)).cuda()
        y = torch.tensor(ys).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logit = model(x)
        loss = lossf(logit.float(), y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += loss.item()
        if step % 100 == 0:
            log("step %d/%d loss %.4f" % (step, a.steps, run_loss / 100))
            run_loss = 0.0
        if step % a.eval_every == 0 or step == a.steps:
            res, sr = dev_report(model, dev, log)
            held = [res[g] for g in res if g not in fakes]
            seen = [res[g] for g in res if g in fakes]
            h = dict(step=step, dev=res, held_mean=float(np.mean(held)) if held else None, seen_mean=float(np.mean(seen)),
                     real_mean=float(sr.mean()), real_std=float(sr.std()))
            for name in a.ood:
                h["ood_" + name] = ood_report(model, name, gens, sr, log)
            hist.append(h)
            log("  step %d: held-out mean %s | seen mean %.2f" % (step, "%.2f" % np.mean(held) if held else "-", np.mean(seen)))
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    json.dump(dict(args=vars(a), train_gens=tr_gens, hist=hist), open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    log("=== DONE %s ===" % a.tag)


if __name__ == "__main__":
    main()
