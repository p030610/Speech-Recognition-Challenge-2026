"""Hellcat / Myanmar: candidate generation + MBR selection for translation.

cands : for every row and target language, collect translations of the ASR text from several systems
        (NLLB-1.3B + LoRA checkpoints with n-best beams, SeamlessM4T v2 text-to-text) -> <split>_cands.json
select: minimum-Bayes-risk choice per row = the candidate with the highest mean chrF++ against all other candidates
        (no reference is used), then the organizers' metrics when references are available.

  python mbr.py cands  --split val --asr runs/sm_lora1/val_asr_ep3.json
  python mbr.py select --split val
"""
import argparse, json, os, sys, time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mm_metrics import normalize_ko, report

DATA = r"hellcat_data\t_mm\data"
RUNS = r"hellcat_data\t_mm\runs"
NLLB = "facebook/nllb-200-distilled-1.3B"
TGT = {"en": "eng_Latn", "ko": "kor_Hang"}
SM_TGT = {"en": "eng", "ko": "kor"}


def nbest(m, tok, srcs, tgt, nb=4, bs=4, forced=None):
    out = [None] * len(srcs)
    order = sorted(range(len(srcs)), key=lambda i: -len(srcs[i]))
    for k in range(0, len(order), bs):
        idx = order[k:k + bs]
        inp = tok([srcs[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=200).to("cuda")
        kw = {"forced_bos_token_id": forced} if forced is not None else {"tgt_lang": tgt}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            o = m.generate(**inp, num_beams=nb, num_return_sequences=nb, max_new_tokens=200, **kw)
        txt = tok.batch_decode(o, skip_special_tokens=True)
        for j, i in enumerate(idx):
            out[i] = [t.strip() for t in txt[j * nb:(j + 1) * nb]]
    return out


def cands(a):
    rows = json.load(open(os.path.join(DATA, "my_%s.json" % a.split), encoding="utf-8"))
    asr = json.load(open(a.asr, encoding="utf-8"))
    srcs = [asr[r["id"]]["asr"] if isinstance(asr[r["id"]], dict) else asr[r["id"]] for r in rows]
    C = {r["id"]: {"asr": s, "en": {}, "ko": {}} for r, s in zip(rows, srcs)}
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(NLLB, src_lang="mya_Mymr")
    t0 = time.time()
    for ck in a.loras:
        base = AutoModelForSeq2SeqLM.from_pretrained(NLLB, torch_dtype=torch.bfloat16).cuda()
        m = PeftModel.from_pretrained(base, ck).merge_and_unload().eval() if ck != "none" else base.eval()
        tag = "nllb_" + (os.path.basename(ck) if ck != "none" else "base")
        for t in ("en", "ko"):
            for r, c in zip(rows, nbest(m, tok, srcs, t, forced=tok.convert_tokens_to_ids(TGT[t]))):
                C[r["id"]][t][tag] = c
        print("  %s done (%.0f s)" % (tag, time.time() - t0), flush=True)
        del m, base
        torch.cuda.empty_cache()
    if a.seamless_t2tt:
        from transformers import AutoProcessor, SeamlessM4Tv2ForTextToText
        proc = AutoProcessor.from_pretrained("facebook/seamless-m4t-v2-large")
        m = SeamlessM4Tv2ForTextToText.from_pretrained("facebook/seamless-m4t-v2-large", torch_dtype=torch.float16).cuda().eval()
        proc.tokenizer.src_lang = "mya"
        for t in ("en", "ko"):
            for r, c in zip(rows, nbest(m, proc.tokenizer, srcs, SM_TGT[t])):
                C[r["id"]][t]["seamless_t2tt"] = c
        print("  seamless t2tt done (%.0f s)" % (time.time() - t0), flush=True)
    json.dump(C, open(os.path.join(RUNS, "%s_cands.json" % a.split), "w", encoding="utf-8"), ensure_ascii=False)
    print("EXIT", len(C))


def select(a):
    from sacrebleu.metrics import CHRF
    chrf = CHRF(word_order=2)
    rows = json.load(open(os.path.join(DATA, "my_%s.json" % a.split), encoding="utf-8"))
    C = json.load(open(os.path.join(RUNS, "%s_cands.json" % a.split), encoding="utf-8"))
    systems = sorted(next(iter(C.values()))["en"])
    use = [s for s in systems if not a.systems or s in a.systems]
    preds = {}
    singles = {s: {} for s in use}
    for r in rows:
        c = C[r["id"]]
        p = {"asr": c["asr"]}
        for t in ("en", "ko"):
            pool = []
            for s in use:
                pool += c[t][s][: a.n]
                singles[s].setdefault(r["id"], {"asr": c["asr"]})[t] = c[t][s][0]
            uniq = list(dict.fromkeys(pool))
            if len(uniq) == 1:
                p[t] = uniq[0]
                continue
            norm = (lambda x: normalize_ko(x)) if t == "ko" else (lambda x: x)
            best, bs = None, -1
            for h in uniq:
                sc = sum(chrf.sentence_score(norm(h), [norm(o)]).score for o in pool if o is not h) / max(1, len(pool) - 1)
                if sc > bs:
                    best, bs = h, sc
            p[t] = best
        preds[r["id"]] = p
    if all(r.get("en") for r in rows):
        for s in use:
            report(rows, singles[s], "single " + s)
        report(rows, preds, "MBR(%s, n=%d)" % ("+".join(use), a.n))
    json.dump(preds, open(os.path.join(RUNS, "%s_mbr.json" % a.split), "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cands", "select"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--asr", default="")
    ap.add_argument("--loras", nargs="*", default=[r"hellcat_data\t_mm\runs\nllb_lora2\lora_ep1", r"hellcat_data\t_mm\runs\nllb_lora2\lora_ep2",
                                                    r"hellcat_data\t_mm\runs\nllb_lora2\lora_ep3", "none"])
    ap.add_argument("--seamless_t2tt", type=int, default=1)
    ap.add_argument("--systems", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    {"cands": cands, "select": select}[a.cmd](a)
