"""Hellcat / Trust Your Ears: all stages on one GPU box.

  python -u run_all.py            full run  -> $HC_ROOT/out
  HC_SMOKE=1 python -u run_all.py tiny end-to-end check (few utterances, 1 epoch) -> $HC_ROOT/out_smoke

Finished stages are skipped when their output files exist, so the script can be restarted.
Training and all rule/weight choices use Train only. Eval references are used for scoring only.
"""
import os, sys, json, shutil, subprocess, time, traceback

ROOT = os.environ.setdefault("HC_ROOT", "/workspace/hc")
SMOKE = int(os.environ.get("HC_SMOKE", "0"))
os.environ.setdefault("HC_OUT", os.path.join(ROOT, "out_smoke" if SMOKE else "out"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hc
import torch

T0 = time.time()


def say(*a):
    print("[%5.0fs]" % (time.time() - T0), *a, flush=True)


SPL = {s: hc.load_split(s) for s in ("train", "eval")}
if SMOKE:
    SPL["train"] = (SPL["train"][0][:40], SPL["train"][1])
    SPL["eval"] = (SPL["eval"][0][:24], SPL["eval"][1])
IDS = {s: [x["id"] for x in SPL[s][0]] for s in SPL}
K = 2 if SMOKE else 5
W_CFG = dict(rank=32, epochs=1 if SMOKE else 6, lr=1e-4)
W_BS = [8, 4, 2]                      # tried in order until one fits in GPU memory
Q_CFG = dict(epochs=1 if SMOKE else 3, lr=1e-5)
Q_BS = [(8, 1), (4, 2), (2, 4)]       # (batch, gradient accumulation): effective batch stays 8


def cer(pred, s):
    return hc.micro_cer(pred, SPL[s][1], IDS[s])


def report(tag, name):
    row = []
    for s in ("train", "eval"):
        f = "%s_%s.csv" % (s, name)
        row.append("%s %.3f" % (s, cer(hc.load_pred(f), s)) if hc.have(f) else "%s -" % s)
    say("=== %s: %s ===" % (tag, " | ".join(row)))


# ---------------------------------------------------------------- A. zero-shot candidates
if not (hc.have("train_w_nd.csv") and hc.have("eval_w_nd.csv")):
    proc, model = hc.whisper_load()
    for s in ("train", "eval"):
        hc.save_pred("%s_w_nd.csv" % s, IDS[s], hc.whisper_transcribe(proc, model, SPL[s][0]))
    del proc, model
    hc.free()
report("A1 whisper zero-shot (digit-free)", "w_nd")

if not (hc.have("train_q.csv") and hc.have("eval_q.csv")):
    for s in ("train", "eval"):
        hc.save_pred("%s_q.csv" % s, IDS[s], hc.qwen_transcribe(hc.QWEN, SPL[s][0]))
report("A2 qwen zero-shot", "q")


# ---------------------------------------------------------------- B. Whisper LoRA
def whisper_ft(train_items, refs, seed):
    """Returns (proc, model) fine-tuned with the largest batch in W_BS that fits."""
    while True:
        bs = W_BS[0]
        hc.free()
        proc, model = hc.whisper_load(W_CFG["rank"])
        try:
            hc.whisper_finetune(proc, model, train_items, refs, W_CFG["epochs"], W_CFG["lr"], bs, seed=seed, log=say)
            return proc, model
        except torch.cuda.OutOfMemoryError:
            del proc, model
            hc.free()
            if len(W_BS) == 1:
                raise
            W_BS.pop(0)
            say("whisper LoRA: out of memory at batch %d, retrying with %d" % (bs, W_BS[0]))


try:
    items, refs = SPL["train"]
    by_id = {x["id"]: x for x in items}
    if not hc.have("train_w_ft.csv"):
        oof = {}
        for f, hold in enumerate(hc.folds(IDS["train"], k=K)):
            hs = set(hold)
            say("whisper fold %d (batch %d)" % (f, W_BS[0]))
            proc, model = whisper_ft([x for x in items if x["id"] not in hs], refs, f)
            oof.update(hc.whisper_transcribe(proc, model, [by_id[i] for i in hold]))
            del proc, model
            hc.free()
            say("  fold %d held-out CER so far: %.3f" % (f, hc.micro_cer(oof, refs, list(oof))))
        hc.save_pred("train_w_ft.csv", IDS["train"], oof)
    if not hc.have("eval_w_ft.csv"):
        say("whisper full-train")
        proc, model = whisper_ft(items, refs, 99)
        hc.save_pred("eval_w_ft.csv", IDS["eval"], hc.whisper_transcribe(proc, model, SPL["eval"][0]))
        model.save_pretrained(os.path.join(hc.OUT, "whisper_lora_full"))
        del proc, model
        hc.free()
except Exception:
    traceback.print_exc()
    say("=== B FAILED ===")
    hc.free()
report("B whisper LoRA (train=out-of-fold)", "w_ft")


# ---------------------------------------------------------------- C. Qwen3-ASR full fine-tuning
def qwen_ft(train_items, dev_items, refs, d):
    while True:
        bs, ga = Q_BS[0]
        try:
            return hc.qwen_finetune(train_items, dev_items, refs, d, bs=bs, grad_acc=ga, log=say, **Q_CFG)
        except RuntimeError:
            log = open(os.path.join(d, "sft.log"), encoding="utf-8").read()
            if "out of memory" not in log.lower() or len(Q_BS) == 1:
                raise
            Q_BS.pop(0)
            say("qwen SFT: out of memory at batch %d, retrying with %s" % (bs, Q_BS[0]))


try:
    items, refs = SPL["train"]
    by_id = {x["id"]: x for x in items}
    if not hc.have("train_q_ft.csv"):
        oof = {}
        for f, hold in enumerate(hc.folds(IDS["train"], k=K)):
            hs = set(hold)
            d = os.path.join(ROOT, "qft", "fold%d" % f)
            say("qwen fold %d %s" % (f, Q_BS[0]))
            ck = qwen_ft([x for x in items if x["id"] not in hs], [by_id[i] for i in hold[:16]], refs, d)
            oof.update(hc.qwen_transcribe(ck, [by_id[i] for i in hold]))
            say("  fold %d held-out CER so far: %.3f" % (f, hc.micro_cer(oof, refs, list(oof))))
            shutil.rmtree(d, ignore_errors=True)
        hc.save_pred("train_q_ft.csv", IDS["train"], oof)
    if not hc.have("eval_q_ft.csv"):
        say("qwen full-train")
        d = os.path.join(ROOT, "qft", "full")
        ck = qwen_ft(items, items[:16], refs, d)
        hc.save_pred("eval_q_ft.csv", IDS["eval"], hc.qwen_transcribe(ck, SPL["eval"][0]))
        shutil.rmtree(d, ignore_errors=True)
except Exception:
    traceback.print_exc()
    say("=== C FAILED ===")
report("C qwen fine-tuned (train=out-of-fold)", "q_ft")


# ---------------------------------------------------------------- D. fusion (tuned on Train only)
def cands(s):
    ids = IDS[s]
    nd = hc.load_pred("%s_w_nd.csv" % s)
    J = lambda p: {i: hc.jjeom(hc.digit_patch(p[i], nd[i])) for i in ids}
    c = {"w_nd": J(nd), "q": J(hc.load_pred("%s_q.csv" % s)), "draft": J({x["id"]: x["draft"] for x in SPL[s][0]})}
    for n in ("w_ft", "q_ft"):
        if hc.have("train_%s.csv" % n) and hc.have("eval_%s.csv" % n):
            c[n] = J(hc.load_pred("%s_%s.csv" % (s, n)))
    return c


ct, ce = cands("train"), cands("eval")
say("=== D single candidates (train | eval) ===")
for n in ct:
    say("=== %s: %.3f | %.3f ===" % (n, cer(ct[n], "train"), cer(ce[n], "eval")))
cfg = hc.tune(ct, SPL["train"][1], IDS["train"], procs=min(48, os.cpu_count() or 1))
final = hc.apply_config(ce, cfg, IDS["eval"])
hc.save_pred("hellcat_eval_final.csv", IDS["eval"], final)
ev = cer(final, "eval")
json.dump({"train_cer": cfg[0], "mode": cfg[1], "weights": cfg[2], "eval_cer": ev, "W_CFG": W_CFG, "W_BS": W_BS[0],
           "Q_CFG": Q_CFG, "Q_BS": Q_BS[0], "smoke": SMOKE},
          open(os.path.join(hc.OUT, "summary.json"), "w"), ensure_ascii=False, indent=1)
say("=== D tuned on train: %.3f mode=%s weights=%s ===" % (cfg[0], cfg[1], cfg[2]))
say("=== FINAL eval micro CER: %.4f ===" % ev)
if not SMOKE:
    r = subprocess.run([sys.executable, "-m", "scripts.evaluate", "--references", os.path.join(hc.DATA, "eval", "references.json"),
                        "--predictions", os.path.join(hc.OUT, "hellcat_eval_final.csv")],
                       cwd=hc.REPO, capture_output=True, text=True)
    say("=== official scorer: %s ===" % [l.strip() for l in r.stdout.splitlines() if "micro_cer" in l][:1])
say("=== ALL DONE ===")
