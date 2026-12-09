"""Hellcat / K-NumASR: transcribe a list of audio files with Qwen3-ASR (base or fine-tuned) and write the challenge's
prediction jsonl ({"id", "category", "ref", "hyp"}) for the given metadata.

  python run_qwen_asr.py --meta <metadata.csv> --audio_root <dir> --out <pred.jsonl> [--ckpt <dir>] [--context "..."]
metadata.csv needs: id, category, text, audio (relative path).  --context is passed to Qwen3-ASR as text context.
"""
import argparse, csv, json, os, time

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", nargs="+", required=True)
    ap.add_argument("--audio_root", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default="Qwen/Qwen3-ASR-1.7B")
    ap.add_argument("--context", default="")
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    rows = []
    for m, root in zip(a.meta, a.audio_root):
        for r in csv.DictReader(open(m, encoding="utf-8")):
            rows.append({"id": r["id"], "category": r["category"], "ref": r["text"], "path": os.path.join(root, r["audio"])})
    from qwen_asr import Qwen3ASRModel
    model = Qwen3ASRModel.from_pretrained(a.ckpt, dtype=torch.bfloat16, device_map="cuda:0", max_new_tokens=256)
    t0 = time.time()
    hyps = []
    for i in range(0, len(rows), a.bs):
        chunk = rows[i:i + a.bs]
        kw = {"context": [a.context] * len(chunk)} if a.context else {}
        res = model.transcribe(audio=[r["path"] for r in chunk], language="Korean", **kw)
        hyps += [(x.text or "").strip() for x in res]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r, h in zip(rows, hyps):
            f.write(json.dumps({"id": r["id"], "category": r["category"], "ref": r["ref"], "hyp": h}, ensure_ascii=False) + "\n")
    print("wrote %d predictions -> %s (%.0f s)" % (len(rows), a.out, time.time() - t0))


if __name__ == "__main__":
    main()
