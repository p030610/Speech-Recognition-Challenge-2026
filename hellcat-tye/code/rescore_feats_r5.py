"""Hellcat / Trust Your Ears, round 5: as stage 3, with SenseVoiceSmall transcripts (five speeds) added to the fusion.
Hellcat / Trust Your Ears, stage 3: scores for confusion-set rescoring.

For every utterance: the ROVER transcript plus its single-edit alternatives are scored by
  - language models (total log-probability of the text), and
  - fine-tuned Whisper models, teacher-forced on the audio (log P(text | audio)).
Train utterances are scored with the fold model that did NOT see them; Eval with the full-Train model.
Output: $HC_OUT/rescore_feats.json. Nothing here reads Eval references.
"""
import os, sys, json, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.setdefault("HC_ROOT", os.path.dirname(HERE))
os.environ.setdefault("HC_OUT", os.path.join(ROOT, "out"))
os.environ.setdefault("HC_DATA", os.path.join(ROOT, "data"))
os.environ.setdefault("HC_REPO", os.path.join(ROOT, "TURST-YOUR-EARS"))
sys.path.insert(0, os.path.join(HERE, "colab"))
import hc, rs
import torch

T0 = time.time()


def say(*a):
    print("[%5.0fs]" % (time.time() - T0), *a, flush=True)


LIMIT = int(os.environ.get("HC_LIMIT", "0"))
LLMS = [("kanana2b", "kakaocorp/kanana-1.5-2.1b-instruct-2505"), ("midm_mini", "K-intelligence/Midm-2.0-Mini-Instruct")]
AMS = [("w_ft_b", "openai/whisper-large-v3"), ("w_turbo_ft", "openai/whisper-large-v3-turbo")]
AMS = [a for a in AMS if a[0] in os.environ.get("AM_TAGS", "w_ft_b w_turbo_ft").split()]
PREFIX = "다음은 한국어 뉴스 기사의 한 문장이다.\n"
ADAPT = os.environ.get("HC_ADAPT", os.path.join(ROOT, "adapters"))
SVWS = [float(w) for w in os.environ.get("SV_WEIGHTS", "0.5 1.0").split()]
CACHE = os.path.join(hc.OUT, "r5_score_cache.json")
SV = json.load(open(os.path.join(hc.OUT, "sensevoice.json"), encoding="utf-8"))
SPEEDS = sorted(next(iter(SV["train"].values())))

cfg = json.load(open(os.path.join(hc.OUT, "summary_r2.json")))
NAMES = [n for n, w in cfg["weights"].items() if w > 0]
W = [cfg["weights"][n] for n in NAMES]
SPL = {s: hc.load_split(s) for s in ("train", "eval")}
if LIMIT:
    SPL = {s: (SPL[s][0][:LIMIT], SPL[s][1]) for s in SPL}
IDS = {s: [x["id"] for x in SPL[s][0]] for s in SPL}
ALL_TRAIN_IDS = [x["id"] for x in hc.load_split("train")[0]]
FOLD_OF = {i: f for f, hold in enumerate(hc.folds(ALL_TRAIN_IDS)) for i in hold}

DATA_BY_W = {w: {} for w in SVWS}  # weight -> split -> id -> {base, alts}
for s in SPL:
    ids = IDS[s]
    sp = hc.load_pred("%s_%s.csv" % (s, cfg["patch_source"]))
    J = lambda p: {i: hc.jjeom(hc.digit_patch(p[i], sp[i])) for i in ids}
    C = {n: J({x["id"]: x["draft"] for x in SPL[s][0]} if n == "draft" else hc.load_pred("%s_%s.csv" % (s, n))) for n in NAMES}
    for w in SVWS:
        DATA_BY_W[w][s] = {}
        for i in ids:
            sv = [hc.jjeom(hc.digit_patch(SV[s][i][k], sp[i])) for k in SPEEDS]
            base, alts = rs.region_alternatives([C[n][i] for n in NAMES] + sv, W + [w * sum(W) / len(W)] * len(sv))
            DATA_BY_W[w][s][i] = dict(base=base, alts=alts)
        say(s, "weight", w, "utterances", len(ids), "alternatives", sum(len(v["alts"]) for v in DATA_BY_W[w][s].values()))
# union over weights: every text that any weight needs is scored once
data = {s: {i: dict(base=None, alts=[]) for i in DATA_BY_W[SVWS[0]][s]} for s in DATA_BY_W[SVWS[0]]}
UNION = {s: {i: sorted({t for w in SVWS for t in [DATA_BY_W[w][s][i]["base"]] + [a["text"] for a in DATA_BY_W[w][s][i]["alts"]]}) for i in data[s]} for s in data}

texts = sorted({t for s in UNION for v in UNION[s].values() for t in v})
say("unique texts", len(texts))
scores = json.load(open(CACHE, encoding="utf-8")) if os.path.exists(CACHE) else {}  # feature -> {text or "id	text": score}


def save_cache():
    json.dump(scores, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)


# ---------------------------------------------------------------- language models
def lm_scores(name):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16, device_map="cuda:0").eval()
    npre = len(tok(PREFIX).input_ids)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    out = {}
    order = sorted(texts, key=len)
    for b in range(0, len(order), 32):
        chunk = order[b:b + 32]
        enc = tok([PREFIX + t for t in chunk], return_tensors="pt", padding=True).to("cuda:0")
        with torch.no_grad():
            lp = model(**enc).logits.float().log_softmax(-1)
        tgt = enc.input_ids[:, 1:]
        tl = lp[:, :-1].gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        mask = enc.attention_mask[:, 1:].clone().float()
        mask[:, :npre - 1] = 0  # the prefix itself is not scored
        tot = (tl * mask).sum(-1)
        for t, v, m in zip(chunk, tot.tolist(), mask.sum(-1).tolist()):
            out[t] = [v, m]
    del model
    hc.free()
    return out


for key, name in LLMS:
    if "lm_" + key in scores and all(t in scores["lm_" + key] for t in texts):
        say("LM cached:", key)
        continue
    try:
        scores["lm_" + key] = lm_scores(name)
        save_cache()
        say("LM done:", key)
    except Exception as e:
        import traceback
        traceback.print_exc()
        say("=== LM %s FAILED ===" % key)


# ---------------------------------------------------------------- audio-conditioned scores (teacher forcing)
def am_scores(tag, name):
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    from peft import PeftModel
    proc = WhisperProcessor.from_pretrained(name)
    proc.tokenizer.set_prefix_tokens(language="ko", task="transcribe")
    tok = proc.tokenizer
    base = WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=torch.bfloat16).to("cuda")
    model = PeftModel.from_pretrained(base, os.path.join(ADAPT, tag, "full"), adapter_name="full")
    for f in range(5):
        model.load_adapter(os.path.join(ADAPT, tag, "fold%d" % f), adapter_name="fold%d" % f)
    model.eval()
    start = base.config.decoder_start_token_id
    out = {}
    groups = {}  # adapter -> [(split, id)]
    for s in data:
        for i in data[s]:
            groups.setdefault("fold%d" % FOLD_OF[i] if s == "train" else "full", []).append((s, i))
    by_id = {s: {x["id"]: x for x in SPL[s][0]} for s in SPL}
    for ad, lst in groups.items():
        model.set_adapter(ad)
        for s, i in lst:
            tx = UNION[s][i]
            x = proc(hc._audio(by_id[s][i]["path"]), sampling_rate=16000, return_tensors="pt").input_features.cuda()
            for b in range(0, len(tx), 8):
                chunk = tx[b:b + 8]
                lab = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=440)
                y = lab.input_ids.masked_fill(lab.attention_mask == 0, -100)
                if (y[:, 0] == start).all():
                    y = y[:, 1:]
                y = y.cuda()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(input_features=x.expand(len(chunk), -1, -1), labels=y).logits
                lp = lg.float().log_softmax(-1)
                m = (y != -100)
                tl = lp.gather(-1, y.clamp(min=0).unsqueeze(-1)).squeeze(-1) * m
                for t, val, n in zip(chunk, tl.sum(-1).tolist(), m.sum(-1).tolist()):
                    out[i + "\t" + t] = [val, n]
        say("  AM", tag, ad, "done", len(lst), flush=True) if False else say("  AM", tag, ad, "done", len(lst))
    del model, base
    hc.free()
    return out


for tag, name in AMS:
    if "am_" + tag in scores:
        say("AM cached:", tag)
        continue
    try:
        scores["am_" + tag] = am_scores(tag, name)
        save_cache()
        say("AM done:", tag)
    except Exception:
        import traceback
        traceback.print_exc()
        say("=== AM %s FAILED ===" % tag)

for w in SVWS:
    OUTF = os.path.join(hc.OUT, "rescore_feats_sv%s.json" % w)
    json.dump(dict(names=NAMES + ["sv_" + k for k in SPEEDS], weights=W + [w * sum(W) / len(W)] * len(SPEEDS), sv_weight=w, patch_source=cfg["patch_source"],
                   data=DATA_BY_W[w], scores=scores), open(OUTF, "w", encoding="utf-8"), ensure_ascii=False)
    say("wrote", OUTF, "features:", list(scores))
say("=== ALL DONE ===")
