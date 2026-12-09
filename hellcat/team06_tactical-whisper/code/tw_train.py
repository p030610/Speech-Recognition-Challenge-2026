"""Hellcat / Tactical Whisper: LoRA adapter for openai/whisper-small.

Training audio = LibriSpeech TRAIN splits only, degraded on the fly with the organizers' own
TacticalAudioDegrader (src/preprocess.py). Progress is checked on test-clean utterances.
The challenge evaluation utterances (clean validation) are never read here.

  python tw_train.py --tag pilot --max_steps 60
  python tw_train.py --tag t100 --epochs 8
"""
import argparse, io, json, math, os, random, sys, time
import numpy as np
import soundfile as sf
import torch

UP = os.environ.get("TW_UPSTREAM", r"Speech-Challenge-2026")
OUT = os.environ.get("TW_OUT", r"hellcat_data\t06_tw\runs")
sys.path.insert(0, UP)
MODEL = "openai/whisper-small"
DS = "openslr/librispeech_asr"


def open_ds(specs):
    from datasets import Audio, concatenate_datasets, load_dataset
    parts = []
    for s in specs:
        cfg, split = s.split(":")
        parts.append(load_dataset(DS, cfg, split=split).cast_column("audio", Audio(decode=False)).select_columns(["audio", "text"]))
    return concatenate_datasets(parts) if len(parts) > 1 else parts[0]


def tools(snr_lo, snr_hi):
    from transformers import WhisperFeatureExtractor, WhisperTokenizer
    from src.preprocess import TacticalAudioDegrader
    fe = WhisperFeatureExtractor.from_pretrained(MODEL)
    tok = WhisperTokenizer.from_pretrained(MODEL, language="en", task="transcribe")
    deg = TacticalAudioDegrader(min_snr_db=snr_lo, max_snr_db=snr_hi, central_freq=1400.0, q=0.707)
    return fe, tok, deg


class Train(torch.utils.data.Dataset):
    """snr = main SNR range; with probability p2 an utterance uses the milder range snr2 instead.
    speed = (lo, hi, p): with probability p the utterance is played lo..hi times faster (resampling)."""

    def __init__(self, specs, snr, snr2, p2, speed):
        self.specs, self.snr, self.snr2, self.p2, self.speed = specs, snr, snr2, p2, speed
        self.n = len(open_ds(specs))
        self.ds = None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.ds is None:
            torch.set_num_threads(1)
            self.ds = open_ds(self.specs)
            self.fe, self.tok, self.deg = tools(*self.snr)
            self.deg2 = tools(*self.snr2)[2]
        while True:
            r = self.ds[i]
            x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            if self.speed[2] > 0 and random.random() < self.speed[2]:
                import soxr
                f = random.uniform(self.speed[0], self.speed[1])
                x = soxr.resample(x, sr, int(round(sr / f))).astype(np.float32)
            if len(x) <= 30 * sr:
                break
            i = random.randrange(self.n)
        y = (self.deg2 if random.random() < self.p2 else self.deg).degrade_audio(x, sr)
        feat = self.fe(y, sampling_rate=sr).input_features[0]
        ids = self.tok(" " + r["text"].lower()).input_ids
        return torch.from_numpy(np.asarray(feat, dtype=np.float32)), ids


def seed_worker(_):
    s = torch.initial_seed() % 2 ** 32
    random.seed(s)
    np.random.seed(s)


def collate(batch):
    feats = torch.stack([b[0] for b in batch])
    L = max(len(b[1]) for b in batch) - 1
    dec = torch.full((len(batch), L), 50257, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    for k, (_, ids) in enumerate(batch):
        dec[k, :len(ids) - 1] = torch.tensor(ids[:-1])
        lab[k, :len(ids) - 1] = torch.tensor(ids[1:])
    return feats, dec, lab


def build_dev(n, seed=1234):
    """Fixed degraded test-clean subset for progress checks (not the challenge evaluation set)."""
    ds = open_ds(["clean:test"])
    fe, tok, deg = tools(-5.0, 0.0)
    idx = random.Random(seed).sample(range(len(ds)), n)
    random.seed(seed)
    np.random.seed(seed)
    feats, refs = [], []
    for i in idx:
        r = ds[i]
        x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        feats.append(torch.from_numpy(np.asarray(fe(deg.degrade_audio(x, sr), sampling_rate=sr).input_features[0], dtype=np.float32)))
        refs.append(r["text"].strip().upper())
    return torch.stack(feats), refs, tok


@torch.no_grad()
def dev_eval(model, feats, refs, tok, bs=16):
    import jiwer
    model.eval()
    preds = []
    for b in range(0, len(feats), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ids = model.generate(feats[b:b + bs].cuda())
        preds += [t.strip().upper() for t in tok.batch_decode(ids, skip_special_tokens=True)]
    model.train()
    return jiwer.wer(refs, preds), jiwer.cer(refs, preds), preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--splits", nargs="+", default=["clean:train.100"])
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--bs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--r", type=int, default=64)
    ap.add_argument("--alpha", type=int, default=128)
    ap.add_argument("--targets", nargs="+", default=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"])
    ap.add_argument("--snr", type=float, nargs=2, default=[-6.0, 1.0])
    ap.add_argument("--snr2", type=float, nargs=2, default=[1.0, 10.0])
    ap.add_argument("--p2", type=float, default=0.2)
    ap.add_argument("--speed", type=float, nargs=3, default=[0.9, 1.1, 0.5], help="lo hi probability")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--dev_n", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out = os.path.join(OUT, a.tag)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "train.log"), "a", encoding="utf-8")

    def say(*s):
        line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in s)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)
    from peft import LoraConfig, get_peft_model
    from transformers import WhisperForConditionalGeneration

    train = Train(a.splits, a.snr, a.snr2, a.p2, a.speed)
    steps = a.max_steps or int(a.epochs * len(train) / a.bs)
    say("args", json.dumps(vars(a)))
    say("train utterances %d | batch %d | steps %d" % (len(train), a.bs, steps))
    dl = torch.utils.data.DataLoader(train, batch_size=a.bs, shuffle=True, num_workers=a.workers, collate_fn=collate, drop_last=True,
                                     persistent_workers=True, prefetch_factor=4, worker_init_fn=seed_worker, pin_memory=True)

    model = WhisperForConditionalGeneration.from_pretrained(MODEL)
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=a.alpha, target_modules=a.targets, lora_dropout=0.0, bias="none"))
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    say("trainable parameters %.2fM" % (n_tr / 1e6))
    model.cuda().train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / a.warmup, max(0.0, (steps - s) / max(1, steps - a.warmup))))

    dev_feats, dev_refs, tok = build_dev(a.dev_n)
    w, c, _ = dev_eval(model, dev_feats, dev_refs, tok)
    say("step 0 | dev(test-clean %d, degraded) WER %.2f%% CER %.2f%%" % (a.dev_n, 100 * w, 100 * c))

    step, t0, run_loss, seen = 0, time.time(), 0.0, 0
    done = False
    while not done:
        for feats, dec, lab in dl:
            feats, dec, lab = feats.cuda(non_blocking=True), dec.cuda(non_blocking=True), lab.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_features=feats, decoder_input_ids=dec, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            run_loss += loss.item()
            seen += 1
            if step % 50 == 0:
                el = time.time() - t0
                say("step %d/%d (%.1f%%) | loss %.4f | lr %.2e | %.1f utt/s | elapsed %.0f min | left %.0f min | gpu %.1f GB" % (
                    step, steps, 100 * step / steps, run_loss / seen, sched.get_last_lr()[0], step * a.bs / el, el / 60,
                    (steps - step) * el / step / 60, torch.cuda.max_memory_allocated() / 2 ** 30))
                run_loss, seen = 0.0, 0
            if step % a.eval_every == 0 or step == steps:
                w, c, preds = dev_eval(model, dev_feats, dev_refs, tok)
                say("=== step %d | dev(test-clean %d, degraded) WER %.2f%% CER %.2f%% ===" % (step, a.dev_n, 100 * w, 100 * c))
                model.save_pretrained(os.path.join(out, "step_%06d" % step))
                json.dump({"step": step, "wer": w, "cer": c, "preds": preds[:20], "refs": dev_refs[:20]},
                          open(os.path.join(out, "dev_%06d.json" % step), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            if step >= steps:
                done = True
                break
    say("EXIT finished", out)


if __name__ == "__main__":
    main()
