"""Hellcat system for Trust Your Ears (tye-ko-asr-v2).
Every rule/weight here is derived from Train only. Eval references are used for scoring only."""
import csv, json, os, re, sys, random, difflib, itertools, subprocess, time, gc
ROOT = os.environ.get("HC_ROOT", "/content/hc")
DATA = os.environ.get("HC_DATA", os.path.join(ROOT, "data"))
OUT = os.environ.get("HC_OUT", os.path.join(ROOT, "out"))
REPO = os.environ.get("HC_REPO", os.path.join(ROOT, "TURST-YOUR-EARS"))
sys.path.insert(0, REPO)
from server.scoring import normalize as _normalize, distance as _distance  # organizer's normalization and edit distance
from functools import lru_cache

# The weight search calls these millions of times on the same strings, so results are memoised.
normalize = lru_cache(maxsize=None)(_normalize)
distance = lru_cache(maxsize=None)(_distance)


@lru_cache(maxsize=None)
def _opcodes(a, b):
    return difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()


# ---------------------------------------------------------------- data / scoring
def load_split(split):
    d = os.path.join(DATA, split)
    items = json.load(open(os.path.join(d, "inputs.json"), encoding="utf-8"))["items"]
    refs = {x["id"]: x["reference"] for x in json.load(open(os.path.join(d, "references.json"), encoding="utf-8"))["items"]}
    for x in items:
        x["path"] = os.path.join(d, x["audio"])
    return items, refs


def load_pred(name):
    with open(name if os.path.isabs(name) else os.path.join(OUT, name), encoding="utf-8", newline="") as f:
        return {r["id"]: r["prediction"] for r in csv.DictReader(f)}


def save_pred(name, ids, pred):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "prediction"])
        for i in ids:
            w.writerow([i, pred[i]])


def have(name):
    return os.path.exists(os.path.join(OUT, name))


def micro_cer(pred, refs, ids=None):
    e = n = 0
    for i in (ids or refs):
        rn = normalize(refs[i])
        e += distance(rn, normalize(pred.get(i, "")))
        n += len(rn)
    return 100.0 * e / n


def folds(ids, k=5, seed=0):
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    return [ids[f::k] for f in range(k)]


# ---------------------------------------------------------------- text rules (from Train)
SYM = re.compile(r"[0-9A-Za-z%$℃°]")
NUM = "영공일이삼사오육칠팔구십백천만억조"


def digit_patch(a, b):
    """Where `a` has digits/latin/symbols, take the aligned span from digit-free hypothesis `b`."""
    if not SYM.search(a):
        return a
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        seg = a[i1:i2]
        out.append(seg if tag == "equal" or not SYM.search(seg) else b[j1:j2])
    res = "".join(out)
    return b if SYM.search(res) else res


def jjeom(t):
    """References write the decimal point between number words as a tensed syllable."""
    return re.sub("(?<=[" + NUM + "])\\s?점\\s?(?=[" + NUM + "])", "쩜", t)


# ---------------------------------------------------------------- combination (no references)
def mbr(hyps, weights):
    norm = [normalize(h) for h in hyps]
    best, bi = None, 0
    for a in range(len(hyps)):
        c = sum(weights[b] * distance(norm[b], norm[a]) / max(1, len(norm[b])) for b in range(len(hyps)) if b != a)
        c -= 1e-6 * weights[a]
        if best is None or c < best:
            best, bi = c, a
    return bi


def rover(hyps, weights):
    """Character-level weighted voting. Other hypotheses are aligned to a pivot; spaces follow the pivot."""
    p = mbr(hyps, weights)
    raw = hyps[p]
    P = raw.replace(" ", "")
    if not P:
        return raw
    slot = [dict() for _ in P]
    gap = [dict() for _ in range(len(P) + 1)]
    tot = sum(weights)
    for k, h in enumerate(hyps):
        H = h.replace(" ", "")
        w = weights[k]
        if k == p:
            for i, ch in enumerate(P):
                slot[i][ch] = slot[i].get(ch, 0) + w
            continue
        for tag, i1, i2, j1, j2 in _opcodes(P, H):
            if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
                for d in range(i2 - i1):
                    slot[i1 + d][H[j1 + d]] = slot[i1 + d].get(H[j1 + d], 0) + w
            elif tag == "insert":
                gap[i1][H[j1:j2]] = gap[i1].get(H[j1:j2], 0) + w
            else:  # delete, or replace with unequal lengths: the whole segment votes at the first slot
                seg = H[j1:j2]
                slot[i1][seg] = slot[i1].get(seg, 0) + w
                for i in range(i1 + 1, i2):
                    slot[i][""] = slot[i].get("", 0) + w

    def gap_pick(g):
        if not g:
            return ""
        s, v = max(g.items(), key=lambda kv: kv[1])
        return s if v > tot / 2 else ""

    chars = []
    for i in range(len(P)):
        best = max(slot[i].items(), key=lambda kv: (kv[1], kv[0] == P[i]))[0]
        chars.append(gap_pick(gap[i]) + best)
    res, idx = [], 0
    for ch in raw:  # re-insert the pivot's spaces
        if ch == " ":
            res.append(" ")
        else:
            res.append(chars[idx])
            idx += 1
    return re.sub(r"\s+", " ", "".join(res) + gap_pick(gap[len(P)])).strip()


def combine(cands, weights, mode, ids):
    names = list(cands)
    out = {}
    for i in ids:
        hyps = [cands[n][i] for n in names]
        out[i] = rover(hyps, weights) if mode == "rover" else hyps[mbr(hyps, weights)]
    return out


_TUNE_CTX = None


def _tune_eval(ws):
    cands, refs, ids, names = _TUNE_CTX
    sub = {n: cands[n] for n, w in zip(names, ws) if w > 0}
    sw = [w for w in ws if w > 0]
    return [(micro_cer(combine(sub, sw, mode, ids), refs, ids), mode, ws) for mode in ("mbr", "rover")]


def tune(cands, refs, ids, grid=(0.0, 0.5, 1.0, 1.5, 2.0), procs=1):
    """Grid-search weights and mode on Train only. Returns (cer, mode, {name: weight}).
    procs > 1 spreads the search over worker processes (Linux only: uses fork)."""
    global _TUNE_CTX
    names = list(cands)
    combos = [ws for ws in itertools.product(grid, repeat=len(names)) if sum(w > 0 for w in ws) >= 2]
    _TUNE_CTX = (cands, refs, ids, names)
    if procs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(procs) as pool:
            res = pool.map(_tune_eval, combos, chunksize=8)
    else:
        res = map(_tune_eval, combos)
    best = None
    for group in res:  # same order as a plain nested loop, so ties resolve identically
        for c, mode, ws in group:
            if best is None or c < best[0] - 1e-9:
                best = (c, mode, dict(zip(names, ws)))
    return best


def tune_cd(cands, refs, ids, grid=(0.0, 0.5, 1.0, 1.5, 2.0, 3.0), starts=(1.0, 0.0), log=None):
    """Coordinate-descent weight search for many candidates (the full grid grows as len(grid)**n).
    Train only. Returns (cer, mode, {name: weight})."""
    names = list(cands)

    def score(ws, mode):
        if sum(w > 0 for w in ws) < 2:
            return 1e9
        sub = {n: cands[n] for n, w in zip(names, ws) if w > 0}
        return micro_cer(combine(sub, [w for w in ws if w > 0], mode, ids), refs, ids)

    singles = sorted(names, key=lambda n: micro_cer(cands[n], refs, ids))
    best = None
    for mode in ("rover", "mbr"):
        for st in starts:
            ws = [st] * len(names)
            if st == 0.0:  # start from the two best single systems
                for n in singles[:2]:
                    ws[names.index(n)] = 1.0
            cur = score(ws, mode)
            improved = True
            while improved:
                improved = False
                for k in range(len(names)):
                    for g in grid:
                        if g == ws[k]:
                            continue
                        trial = ws[:k] + [g] + ws[k + 1:]
                        c = score(trial, mode)
                        if c < cur - 1e-9:
                            ws, cur, improved = trial, c, True
            if log:
                log("  tune_cd %s start=%s -> %.3f %s" % (mode, st, cur, dict(zip(names, ws))))
            if best is None or cur < best[0] - 1e-9:
                best = (cur, mode, dict(zip(names, ws)))
    return best


def apply_config(cands, cfg, ids):
    _, mode, wd = cfg
    sub = {n: cands[n] for n, w in wd.items() if w > 0}
    return combine(sub, [w for w in wd.values() if w > 0], mode, ids)


# ---------------------------------------------------------------- Whisper
WHISPER = "openai/whisper-large-v3"


def _audio(path):
    import soundfile as sf
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(1)
    assert sr == 16000, sr
    return wav


def whisper_load(lora_rank=0, name=None):
    import torch
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    name = name or WHISPER
    proc = WhisperProcessor.from_pretrained(name)
    proc.tokenizer.set_prefix_tokens(language="ko", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=torch.float32).to("cuda")
    if lora_rank:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=lora_rank, lora_alpha=2 * lora_rank, lora_dropout=0.05,
                               target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]))
    return proc, model


def whisper_suppress(proc, model):
    tok = proc.tokenizer
    pat = re.compile(r"[0-9A-Za-z%$€£¥℃°+=#&@]")
    bad = [i for i in range(tok.vocab_size) if i < tok.eos_token_id and pat.search(tok.decode([i]))]
    return sorted(set((model.generation_config.suppress_tokens or []) + bad))


def whisper_transcribe(proc, model, items, bs=8, beams=5):
    """Beam search keeps a cross-attention cache per beam (about 0.25-0.5 GB per beam for large-v3),
    so the batch is halved automatically when the GPU runs out of memory."""
    import torch
    model.eval()
    sup = whisper_suppress(proc, model)
    out = {}
    b = 0
    while b < len(items):
        chunk = items[b:b + bs]
        try:
            x = proc([_audio(it["path"]) for it in chunk], sampling_rate=16000, return_tensors="pt").input_features.cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                g = model.generate(input_features=x, language="ko", task="transcribe", num_beams=beams,
                                   suppress_tokens=sup, max_new_tokens=256)
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            print("  whisper_transcribe: out of memory, batch ->", bs, flush=True)
            x = g = None
            free()
            continue
        for it, t in zip(chunk, proc.tokenizer.batch_decode(g, skip_special_tokens=True)):
            out[it["id"]] = t.strip()
        b += len(chunk)
    return out


def whisper_finetune(proc, model, items, refs, epochs=6, lr=1e-4, bs=16, seed=0, log=print):
    """LoRA fine-tuning with SpecAugment and speed perturbation."""
    import torch
    import numpy as np
    rnd = random.Random(seed)
    torch.manual_seed(seed)
    tok = proc.tokenizer

    def feats(it):
        wav = _audio(it["path"])
        if rnd.random() < 0.5:
            f = rnd.uniform(0.9, 1.1)
            n = int(len(wav) / f)
            wav = np.interp(np.linspace(0, len(wav) - 1, n), np.arange(len(wav)), wav).astype("float32")
        x = proc(wav, sampling_rate=16000, return_tensors="pt").input_features[0]
        T = max(41, min(3000, len(wav) // 160))
        for _ in range(2):
            f0 = rnd.randint(0, x.shape[0] - 16)
            x[f0:f0 + rnd.randint(0, 15), :] = x.min()
            t0 = rnd.randint(0, T - 40)
            x[:, t0:t0 + rnd.randint(0, 40)] = x.min()
        return x

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    nb = (len(items) + bs - 1) // bs
    total = max(4, epochs * nb)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total,
                                                pct_start=min(0.5, max(0.1, 2.5 / total)))  # at least 2 warm-up steps
    order = list(items)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        rnd.shuffle(order)
        tot = 0.0
        for b in range(0, len(order), bs):
            chunk = order[b:b + bs]
            x = torch.stack([feats(it) for it in chunk]).cuda()
            lab = tok([refs[it["id"]] for it in chunk], return_tensors="pt", padding=True)
            y = lab.input_ids.masked_fill(lab.attention_mask == 0, -100)
            if (y[:, 0] == model.config.decoder_start_token_id).all():
                y = y[:, 1:]  # forward() re-adds the start token
            y = y.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_features=x, labels=y).loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
        log("  epoch %d/%d loss %.4f (%.0fs)" % (ep + 1, epochs, tot / nb, time.time() - t0))
    return model


def free():
    import torch
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- Qwen3-ASR
QWEN = "Qwen/Qwen3-ASR-1.7B"


def qwen_transcribe(model_path, items, bs=16):
    import torch
    from qwen_asr import Qwen3ASRModel
    m = Qwen3ASRModel.from_pretrained(model_path, dtype=torch.bfloat16, device_map="cuda:0", max_new_tokens=256)
    out = {}
    for b in range(0, len(items), bs):
        chunk = items[b:b + bs]
        res = m.transcribe(audio=[it["path"] for it in chunk], language="Korean")
        for it, r in zip(chunk, res):
            out[it["id"]] = (r.text or "").strip()
    del m
    free()
    return out


def qwen_finetune(train_items, dev_items, refs, out_dir, epochs=3, lr=1e-5, bs=8, grad_acc=1, log=print):
    """Full fine-tuning with the official QwenLM script. Returns the last checkpoint directory."""
    sft = os.path.join(ROOT, "Qwen3-ASR")
    script = os.path.join(sft, "finetuning", "qwen3_asr_sft.py")
    if not os.path.exists(script):
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/QwenLM/Qwen3-ASR.git", sft], check=True)
    os.makedirs(out_dir, exist_ok=True)

    def dump(items, path):
        with open(path, "w", encoding="utf-8") as f:
            for it in items:
                row = {"audio": it["path"], "text": "language Korean<asr_text>" + refs[it["id"]]}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    tr, dv = os.path.join(out_dir, "train.jsonl"), os.path.join(out_dir, "dev.jsonl")
    dump(train_items, tr)
    dump(dev_items, dv)
    steps = max(1, (len(train_items) + bs * grad_acc - 1) // (bs * grad_acc))
    for d in os.listdir(out_dir):  # checkpoints of an earlier failed attempt
        if d.startswith("checkpoint-"):
            import shutil
            shutil.rmtree(os.path.join(out_dir, d), ignore_errors=True)
    # The script copies the processor files into each checkpoint only when --model_path is a local directory.
    from huggingface_hub import snapshot_download
    base = snapshot_download(QWEN)
    cmd = [sys.executable, script, "--model_path", base, "--train_file", tr, "--eval_file", dv,
           "--output_dir", out_dir, "--batch_size", str(bs), "--grad_acc", str(grad_acc), "--lr", str(lr), "--epochs", str(epochs),
           "--save_strategy", "steps", "--save_steps", str(steps), "--save_total_limit", "1",
           "--log_steps", "10", "--num_workers", "2"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    with open(os.path.join(out_dir, "sft.log"), "w", encoding="utf-8") as f:
        f.write(r.stdout + "\n==== STDERR ====\n" + r.stderr)
    if r.returncode != 0:
        log("  qwen SFT failed, last lines:\n" + "\n".join((r.stderr or r.stdout).splitlines()[-25:]))
        raise RuntimeError("qwen SFT failed")
    cks = sorted([d for d in os.listdir(out_dir) if d.startswith("checkpoint-")], key=lambda d: int(d.split("-")[1]))
    return os.path.join(out_dir, cks[-1])
