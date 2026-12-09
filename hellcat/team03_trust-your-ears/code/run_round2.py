"""Hellcat / Trust Your Ears, round 2: more fine-tuned candidates for the fusion.

Each model gets 5-fold out-of-fold Train predictions (for weight selection) and a full-Train model for Eval.
Fold adapters are kept so that held-out utterances can be rescored later.
Finished models are skipped when their output files exist.   HC_ONLY=tag1,tag2 limits the run.
"""
import os, sys, json, shutil, time, traceback

ROOT = os.environ.setdefault("HC_ROOT", "/workspace/hc")
os.environ.setdefault("HC_OUT", os.path.join(ROOT, "out"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hc
import torch

T0 = time.time()


def say(*a):
    print("[%5.0fs]" % (time.time() - T0), *a, flush=True)


SPL = {s: hc.load_split(s) for s in ("train", "eval")}
IDS = {s: [x["id"] for x in SPL[s][0]] for s in SPL}
ONLY = [t for t in os.environ.get("HC_ONLY", "").split(",") if t]
ADAPT = os.path.join(ROOT, "adapters")

WHISPER_RUNS = [  # tag, base model, LoRA rank, epochs, lr, seed offset
    ("w_turbo_ft", "openai/whisper-large-v3-turbo", 32, 8, 1e-4, 200),
    ("w_ft_b", "openai/whisper-large-v3", 64, 8, 1e-4, 100),
    ("w_v2_ft", "openai/whisper-large-v2", 32, 6, 1e-4, 300),
]
QWEN_RUNS = [  # tag, epochs, lr
    ("q_ft_lo", 3, 2e-6),
]


def report(tag):
    row = []
    for s in ("train", "eval"):
        f = "%s_%s.csv" % (s, tag)
        row.append("%s %.3f" % (s, hc.micro_cer(hc.load_pred(f), SPL[s][1], IDS[s])) if hc.have(f) else "%s -" % s)
    say("=== %s: %s ===" % (tag, " | ".join(row)))


def whisper_ft(name, rank, epochs, lr, bs_list, train_items, refs, seed):
    while True:
        bs = bs_list[0]
        hc.free()
        proc, model = hc.whisper_load(rank, name)
        try:
            hc.whisper_finetune(proc, model, train_items, refs, epochs, lr, bs, seed=seed, log=say)
            return proc, model
        except torch.cuda.OutOfMemoryError:
            del proc, model
            hc.free()
            if len(bs_list) == 1:
                raise
            bs_list.pop(0)
            say("%s: out of memory at batch %d, retrying with %d" % (name, bs, bs_list[0]))


items, refs = SPL["train"]
by_id = {x["id"]: x for x in items}
FOLDS = hc.folds(IDS["train"])

for tag, name, rank, epochs, lr, so in WHISPER_RUNS:
    if ONLY and tag not in ONLY:
        continue
    try:
        bs_list = [8, 4, 2]
        if not hc.have("train_%s.csv" % tag):
            oof = {}
            for f, hold in enumerate(FOLDS):
                hs = set(hold)
                say("%s fold %d" % (tag, f))
                proc, model = whisper_ft(name, rank, epochs, lr, bs_list, [x for x in items if x["id"] not in hs], refs, so + f)
                oof.update(hc.whisper_transcribe(proc, model, [by_id[i] for i in hold]))
                model.save_pretrained(os.path.join(ADAPT, tag, "fold%d" % f))
                del proc, model
                hc.free()
                say("  %s fold %d held-out CER so far: %.3f" % (tag, f, hc.micro_cer(oof, refs, list(oof))))
            hc.save_pred("train_%s.csv" % tag, IDS["train"], oof)
        if not hc.have("eval_%s.csv" % tag):
            say("%s full-train" % tag)
            proc, model = whisper_ft(name, rank, epochs, lr, bs_list, items, refs, so + 99)
            hc.save_pred("eval_%s.csv" % tag, IDS["eval"], hc.whisper_transcribe(proc, model, SPL["eval"][0]))
            model.save_pretrained(os.path.join(ADAPT, tag, "full"))
            del proc, model
            hc.free()
    except Exception:
        traceback.print_exc()
        say("=== %s FAILED ===" % tag)
        hc.free()
    report(tag)

for tag, epochs, lr in QWEN_RUNS:
    if ONLY and tag not in ONLY:
        continue
    try:
        if not hc.have("train_%s.csv" % tag):
            oof = {}
            for f, hold in enumerate(FOLDS):
                hs = set(hold)
                d = os.path.join(ROOT, "qft", tag, "fold%d" % f)
                say("%s fold %d" % (tag, f))
                ck = hc.qwen_finetune([x for x in items if x["id"] not in hs], [by_id[i] for i in hold[:16]], refs, d,
                                      epochs=epochs, lr=lr, bs=8, grad_acc=1, log=say)
                oof.update(hc.qwen_transcribe(ck, [by_id[i] for i in hold]))
                say("  %s fold %d held-out CER so far: %.3f" % (tag, f, hc.micro_cer(oof, refs, list(oof))))
                shutil.rmtree(d, ignore_errors=True)
            hc.save_pred("train_%s.csv" % tag, IDS["train"], oof)
        if not hc.have("eval_%s.csv" % tag):
            say("%s full-train" % tag)
            d = os.path.join(ROOT, "qft", tag, "full")
            ck = hc.qwen_finetune(items, items[:16], refs, d, epochs=epochs, lr=lr, bs=8, grad_acc=1, log=say)
            hc.save_pred("eval_%s.csv" % tag, IDS["eval"], hc.qwen_transcribe(ck, SPL["eval"][0]))
            shutil.rmtree(d, ignore_errors=True)
    except Exception:
        traceback.print_exc()
        say("=== %s FAILED ===" % tag)
    report(tag)


# ---------------------------------------------------------------- fusion over everything available
def best_source(s_names):
    """Digit-free fine-tuned Whisper with the lowest Train out-of-fold CER is the number-patch source."""
    ok = [n for n in s_names if n.startswith("w_")]
    return min(ok, key=lambda n: hc.micro_cer(hc.load_pred("train_%s.csv" % n), refs, IDS["train"]))


names = [n for n in ("w_nd", "q", "w_ft", "q_ft", "w_turbo_ft", "w_ft_b", "w_v2_ft", "q_ft_lo")
         if hc.have("train_%s.csv" % n) and hc.have("eval_%s.csv" % n)]
src = best_source(names)
say("patch source:", src)


def cands(s):
    ids = IDS[s]
    sp = hc.load_pred("%s_%s.csv" % (s, src))
    J = lambda p: {i: hc.jjeom(hc.digit_patch(p[i], sp[i])) for i in ids}
    c = {n: J(hc.load_pred("%s_%s.csv" % (s, n))) for n in names}
    c["draft"] = J({x["id"]: x["draft"] for x in SPL[s][0]})
    return c


ct, ce = cands("train"), cands("eval")
say("=== R2 single candidates (train | eval) ===")
for n in ct:
    say("=== %s: %.3f | %.3f ===" % (n, hc.micro_cer(ct[n], refs, IDS["train"]), hc.micro_cer(ce[n], SPL["eval"][1], IDS["eval"])))
cfg = hc.tune_cd(ct, refs, IDS["train"], log=say)
final = hc.apply_config(ce, cfg, IDS["eval"])
hc.save_pred("hellcat_eval_r2.csv", IDS["eval"], final)
ev = hc.micro_cer(final, SPL["eval"][1], IDS["eval"])
json.dump({"train_cer": cfg[0], "mode": cfg[1], "weights": cfg[2], "eval_cer": ev, "patch_source": src,
           "whisper_runs": WHISPER_RUNS, "qwen_runs": QWEN_RUNS},
          open(os.path.join(hc.OUT, "summary_r2.json"), "w"), ensure_ascii=False, indent=1)
say("=== R2 tuned on train: %.3f mode=%s weights=%s ===" % (cfg[0], cfg[1], cfg[2]))
say("=== R2 FINAL eval micro CER: %.4f ===" % ev)
say("=== ALL DONE ===")
