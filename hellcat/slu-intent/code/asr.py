"""Transcribe a manifest with one ASR engine (batched; for making training/selection transcripts).

  python asr.py --engine qwen --manifest data/train_audio/train.jsonl --root data --out out/asr/train_audio.qwen.jsonl

Only audio is read here; the output holds {id, hyp} and nothing else.
"""
import argparse
import time
from pathlib import Path

from slu_common import cap_gpu, load_audio, make_asr, read_jsonl, write_jsonl

cap_gpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=["turbo", "largev3", "qwen"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", required=True, help="folder the manifest's audio paths are relative to")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=16)
    args = ap.parse_args()

    rows = read_jsonl(args.manifest)
    asr = make_asr(args.engine)
    out, t0 = [], time.time()
    for i in range(0, len(rows), args.bs):
        chunk = rows[i:i + args.bs]
        hyps = asr.transcribe([load_audio(Path(args.root) / r["audio"]) for r in chunk])
        out.extend({"id": r["id"], "hyp": h} for r, h in zip(chunk, hyps))
        if (i // args.bs) % 10 == 0:
            print(f"{len(out)}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    write_jsonl(args.out, out)
    print(f"[done] {len(out)} -> {args.out}  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
