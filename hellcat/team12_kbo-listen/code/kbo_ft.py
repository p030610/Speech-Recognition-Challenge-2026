"""Hellcat / KBO-Listen: fine-tune Qwen3-ASR-1.7B to write each chunk's transcript with action codes, then decode chunks.

  python kbo_ft.py --tag pilot --train_clips 200 --epochs 1 --decode dev
  python kbo_ft.py --tag full --epochs 2 --decode dev test
Outputs: $KBO_ROOT/runs/<tag>/{sft.log, out_<split>.json}
"""
import argparse, json, os, random, subprocess, sys, time

ROOT = os.environ.get("KBO_ROOT", "/workspace/kbo")
CH = os.path.join(ROOT, "chunks")
SFT = os.environ.get("QWEN_SFT", "/workspace/hc/Qwen3-ASR/finetuning/qwen3_asr_sft.py")
QWEN = "Qwen/Qwen3-ASR-1.7B"


def base_path():
    from huggingface_hub import snapshot_download
    return snapshot_download(QWEN, local_files_only=True)


def finetune(a, out_dir):
    rows = json.load(open(os.path.join(CH, "train.json"), encoding="utf-8"))
    clips = sorted({r["clip"] for r in rows})
    random.Random(0).shuffle(clips)
    keep = set(clips[:a.train_clips] if a.train_clips else clips)
    rows = [r for r in rows if r["clip"] in keep and r["text"].strip() and r["dur"] <= a.max_sec]
    random.Random(1).shuffle(rows)
    tr, dv = os.path.join(out_dir, "train.jsonl"), os.path.join(out_dir, "dev.jsonl")
    for path, part in ((tr, rows), (dv, rows[:32])):
        with open(path, "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps({"audio": r["path"], "text": "language Korean<asr_text>" + r["text"]}, ensure_ascii=False) + "\n")
    per_epoch = max(1, len(rows) // (a.bs * a.grad_acc))
    print("train chunks %d from %d clips | optimizer steps per epoch %d" % (len(rows), len(keep), per_epoch), flush=True)
    cmd = [sys.executable, SFT, "--model_path", base_path(), "--train_file", tr, "--eval_file", dv, "--output_dir", out_dir,
           "--batch_size", str(a.bs), "--grad_acc", str(a.grad_acc), "--lr", str(a.lr), "--epochs", str(a.epochs),
           "--save_strategy", "steps", "--save_steps", str(per_epoch), "--save_total_limit", "1", "--log_steps", "50", "--num_workers", "8"]
    with open(os.path.join(out_dir, "sft.log"), "w", encoding="utf-8") as log:
        r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    if r.returncode != 0:
        print(open(os.path.join(out_dir, "sft.log"), encoding="utf-8").read()[-3000:])
        raise RuntimeError("SFT failed")
    cks = sorted([d for d in os.listdir(out_dir) if d.startswith("checkpoint-")], key=lambda d: int(d.split("-")[1]))
    return os.path.join(out_dir, cks[-1])


def decode(ckpt, split, out_dir, bs):
    import torch
    from qwen_asr import Qwen3ASRModel
    rows = json.load(open(os.path.join(CH, split + ".json"), encoding="utf-8"))
    order = sorted(range(len(rows)), key=lambda i: -rows[i]["dur"])
    m = Qwen3ASRModel.from_pretrained(ckpt, dtype=torch.bfloat16, device_map="cuda:0", max_new_tokens=384)
    texts, t0 = [None] * len(rows), time.time()
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        res = m.transcribe(audio=[rows[i]["path"] for i in idx], language="Korean")
        for i, r in zip(idx, res):
            texts[i] = (r.text or "").strip()
        if (b // bs) % 20 == 0:
            print("  decode %s %d/%d (%.0fs)" % (split, b + len(idx), len(rows), time.time() - t0), flush=True)
    out = {}
    for r, t in zip(rows, texts):
        out.setdefault(r["clip"], []).append({"k": r["k"], "t": r["t"], "text": t})
    json.dump(out, open(os.path.join(out_dir, "out_%s.json" % split), "w", encoding="utf-8"), ensure_ascii=False)
    del m
    torch.cuda.empty_cache()
    print("=== decoded %s: %d chunks -> %s ===" % (split, len(rows), os.path.join(out_dir, "out_%s.json" % split)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--train_clips", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad_acc", type=int, default=2)
    ap.add_argument("--max_sec", type=float, default=30.0)
    ap.add_argument("--decode", nargs="*", default=["dev"])
    ap.add_argument("--decode_bs", type=int, default=32)
    ap.add_argument("--ckpt", default=None, help="skip training and decode with this checkpoint")
    a = ap.parse_args()
    out_dir = os.path.join(ROOT, "runs", a.tag)
    os.makedirs(out_dir, exist_ok=True)
    ckpt = a.ckpt or finetune(a, out_dir)
    print("=== checkpoint:", ckpt, "===", flush=True)
    for split in a.decode:
        decode(ckpt, split, out_dir, a.decode_bs)


if __name__ == "__main__":
    main()
