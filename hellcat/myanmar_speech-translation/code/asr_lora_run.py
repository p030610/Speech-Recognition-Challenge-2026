"""Hellcat / Myanmar: Myanmar ASR with SeamlessM4T v2 + our LoRA (chosen on validation), with the repetition guard.

  python asr_lora_run.py --split test --lora runs/sm_lora1/lora_ep3 --out test_run2/test_asr.json
"""
import argparse, json, os, sys, time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ft_seamless import NAME, transcribe

DATA = r"hellcat_data\t_mm\data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--lora", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from peft import PeftModel
    from transformers import AutoProcessor, SeamlessM4Tv2ForSpeechToText
    rows = json.load(open(os.path.join(DATA, "my_%s.json" % a.split), encoding="utf-8"))
    proc = AutoProcessor.from_pretrained(NAME)
    m = SeamlessM4Tv2ForSpeechToText.from_pretrained(NAME, torch_dtype=torch.bfloat16).cuda()
    m = PeftModel.from_pretrained(m, a.lora).merge_and_unload().eval()
    t0 = time.time()
    hyps = transcribe(m, proc, [r["audio"] for r in rows], [r["dur"] for r in rows])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({r["id"]: {"asr": h} for r, h in zip(rows, hyps)}, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print("EXIT %d rows (%.0f s)" % (len(rows), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
