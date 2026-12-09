"""Hellcat / Myanmar: zero-shot candidates on the held-out VALIDATION rows (never the test split).

  python mm_zeroshot.py seamless     # SeamlessM4T v2 large: Myanmar ASR, direct speech translation to English / Korean
  python mm_zeroshot.py nllb --model facebook/nllb-200-distilled-1.3B --src gold|<pred json>   # text translation
  python mm_zeroshot.py mms          # MMS-1b-all CTC with the Myanmar adapter
Writes runs/<name>_val.json ({id: {"asr", "en", "ko"}}) and prints the organizers' metrics.
"""
import argparse, json, os, sys, time

import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mm_metrics import report

DATA = r"hellcat_data\t_mm\data"
RUNS = r"hellcat_data\t_mm\runs"


def batches(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["seamless", "nllb", "mms", "pivot"])
    ap.add_argument("--split", default="val", choices=["val"])
    ap.add_argument("--model", default="facebook/nllb-200-distilled-1.3B")
    ap.add_argument("--src", default="gold")
    ap.add_argument("--tag", default="")
    ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)
    refs = json.load(open(os.path.join(DATA, "my_%s.json" % a.split), encoding="utf-8"))
    order = sorted(range(len(refs)), key=lambda i: -refs[i]["dur"])
    preds = {r["id"]: {} for r in refs}
    t0 = time.time()
    if a.what == "seamless":
        from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText
        name = "facebook/seamless-m4t-v2-large"
        proc = AutoProcessor.from_pretrained(name)
        m = SeamlessM4Tv2ForSpeechToText.from_pretrained(name, torch_dtype=torch.float16).cuda().eval()
        for tgt, key in (("mya", "asr"), ("eng", "en"), ("kor", "ko")):
            for b in batches(order, a.bs):
                aud = [sf.read(refs[i]["audio"], dtype="float32")[0] for i in b]
                inp = proc(audios=aud, sampling_rate=16000, return_tensors="pt", padding=True).to("cuda")
                inp["input_features"] = inp["input_features"].half()
                with torch.inference_mode():
                    out = m.generate(**inp, tgt_lang=tgt, num_beams=4, max_new_tokens=256)
                for i, t in zip(b, proc.batch_decode(out, skip_special_tokens=True)):
                    preds[refs[i]["id"]][key] = t.strip()
            print("  seamless %s done (%.0f s)" % (tgt, time.time() - t0), flush=True)
        name_out = "seamless"
    elif a.what == "mms":
        from transformers import AutoProcessor, Wav2Vec2ForCTC
        name = "facebook/mms-1b-all"
        proc = AutoProcessor.from_pretrained(name, target_lang="mya")
        m = Wav2Vec2ForCTC.from_pretrained(name, target_lang="mya", ignore_mismatched_sizes=True).half().cuda().eval()
        for b in batches(order, a.bs):
            aud = [sf.read(refs[i]["audio"], dtype="float32")[0] for i in b]
            inp = proc(aud, sampling_rate=16000, return_tensors="pt", padding=True)
            with torch.inference_mode():
                lg = m(inp.input_values.half().cuda(), attention_mask=inp.get("attention_mask", None).cuda() if inp.get("attention_mask", None) is not None else None).logits
            for i, t in zip(b, proc.batch_decode(lg.argmax(-1))):
                preds[refs[i]["id"]]["asr"] = t.strip()
        name_out = "mms"
    elif a.what == "pivot":
        # Korean from our own English output (my -> en -> ko); English and ASR are copied from --src
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model, src_lang="eng_Latn")
        m = AutoModelForSeq2SeqLM.from_pretrained(a.model, torch_dtype=torch.float16).cuda().eval()
        P = json.load(open(a.src, encoding="utf-8"))
        for b in batches(order, a.bs):
            txt = [P[refs[i]["id"]]["en"] for i in b]
            inp = tok(txt, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
            with torch.inference_mode():
                out = m.generate(**inp, forced_bos_token_id=tok.convert_tokens_to_ids("kor_Hang"), num_beams=5, max_new_tokens=256)
            for i, t in zip(b, tok.batch_decode(out, skip_special_tokens=True)):
                preds[refs[i]["id"]]["ko"] = t.strip()
        for r in refs:
            preds[r["id"]]["asr"] = P[r["id"]]["asr"]
            preds[r["id"]]["en"] = P[r["id"]]["en"]
        name_out = "pivot-%s-%s" % (a.model.split("/")[-1], os.path.basename(a.src).replace("_val.json", ""))
    else:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model, src_lang="mya_Mymr")
        m = AutoModelForSeq2SeqLM.from_pretrained(a.model, torch_dtype=torch.float16).cuda().eval()
        if a.src == "gold":
            src = {r["id"]: r["my"] for r in refs}
        else:
            P = json.load(open(a.src, encoding="utf-8"))
            src = {k: v["asr"] for k, v in P.items()}
        for tgt, key in (("eng_Latn", "en"), ("kor_Hang", "ko")):
            for b in batches(order, a.bs):
                txt = [src[refs[i]["id"]] for i in b]
                inp = tok(txt, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
                with torch.inference_mode():
                    out = m.generate(**inp, forced_bos_token_id=tok.convert_tokens_to_ids(tgt), num_beams=5, max_new_tokens=256)
                for i, t in zip(b, tok.batch_decode(out, skip_special_tokens=True)):
                    preds[refs[i]["id"]][key] = t.strip()
        for r in refs:
            preds[r["id"]]["asr"] = src[r["id"]]
        name_out = "nllb-%s-%s" % (a.model.split("/")[-1], "gold" if a.src == "gold" else os.path.basename(a.src).replace("_val.json", ""))
    name_out += a.tag
    json.dump(preds, open(os.path.join(RUNS, name_out + "_val.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("%s: %.0f s" % (name_out, time.time() - t0))
    report(refs, preds, name_out)


if __name__ == "__main__":
    main()
