"""Hellcat / Myanmar: the final system on the TEST split, run once.

ASR  : SeamlessM4T v2 large, Myanmar transcription (beam 4)                         -> test_asr.json
MT   : NLLB-200 1.3B + our LoRA (chosen on validation: --lora), Myanmar -> English / Korean from the ASR output
Score: the organizers' metric code (mm_metrics.py, from their Evaluation_Colab.ipynb)  -> test_scores.json
Also writes predictions in the organizers' jsonl layout (sample_id, gemma_asr_my, gemma_s2tt_en/ko, generation_status).
"""
import argparse, json, os, sys, time

import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mm_metrics import report
from nllb_lora import translate

DATA = r"hellcat_data\t_mm\data"
OUT = r"hellcat_data\t_mm\test_run"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", default=r"hellcat_data\t_mm\runs\nllb_lora2\lora_ep2")
    ap.add_argument("--bs", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    refs = json.load(open(os.path.join(DATA, "my_test.json"), encoding="utf-8"))
    t0 = time.time()
    asr_p = os.path.join(OUT, "test_asr.json")
    if os.path.exists(asr_p):
        asr = json.load(open(asr_p, encoding="utf-8"))
    else:
        from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText
        name = "facebook/seamless-m4t-v2-large"
        proc = AutoProcessor.from_pretrained(name)
        m = SeamlessM4Tv2ForSpeechToText.from_pretrained(name, torch_dtype=torch.float16).cuda().eval()
        order = sorted(range(len(refs)), key=lambda i: -refs[i]["dur"])
        asr = {}
        for k in range(0, len(order), a.bs):
            b = order[k:k + a.bs]
            aud = [sf.read(refs[i]["audio"], dtype="float32")[0] for i in b]
            inp = proc(audios=aud, sampling_rate=16000, return_tensors="pt", padding=True).to("cuda")
            inp["input_features"] = inp["input_features"].half()
            with torch.inference_mode():
                out = m.generate(**inp, tgt_lang="mya", num_beams=4, max_new_tokens=256)
            for i, t in zip(b, proc.batch_decode(out, skip_special_tokens=True)):
                asr[refs[i]["id"]] = t.strip()
            if (k // a.bs) % 20 == 0:
                print("  ASR %d/%d (%.0f s)" % (k + len(b), len(refs), time.time() - t0), flush=True)
        json.dump(asr, open(asr_p, "w", encoding="utf-8"), ensure_ascii=False)
        del m
        torch.cuda.empty_cache()
    print("ASR done (%.0f s)" % (time.time() - t0), flush=True)
    from peft import PeftModel
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    base = "facebook/nllb-200-distilled-1.3B"
    tok = AutoTokenizer.from_pretrained(base, src_lang="mya_Mymr")
    mt = AutoModelForSeq2SeqLM.from_pretrained(base, torch_dtype=torch.bfloat16).cuda()
    mt = PeftModel.from_pretrained(mt, a.lora).merge_and_unload().eval()
    srcs = [asr[r["id"]] for r in refs]
    preds = {r["id"]: {"asr": asr[r["id"]]} for r in refs}
    for t in ("en", "ko"):
        for r, h in zip(refs, translate(mt, tok, srcs, t)):
            preds[r["id"]][t] = h
        print("MT %s done (%.0f s)" % (t, time.time() - t0), flush=True)
    json.dump(preds, open(os.path.join(OUT, "test_preds.json"), "w", encoding="utf-8"), ensure_ascii=False)
    with open(os.path.join(OUT, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for r in refs:
            p = preds[r["id"]]
            f.write(json.dumps({"sample_id": r["id"], "generation_status": "success", "gemma_asr_my": p["asr"],
                                "gemma_s2tt_en": p["en"], "gemma_s2tt_ko": p["ko"]}, ensure_ascii=False) + "\n")
    rep = report(refs, preds, "Hellcat TEST")
    json.dump(rep, open(os.path.join(OUT, "test_scores.json"), "w", encoding="utf-8"), indent=1)
    print("EXIT (%.0f s)" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
