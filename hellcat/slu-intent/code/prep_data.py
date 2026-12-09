"""Rebuild the challenge splits exactly as the host's data/prepare_data.py does.

Same rule: Speech-MASSIVE ko-KR `validation` split, GroupShuffleSplit over speaker_id,
test_size=0.3, random_state=42.  The eval IDs produced here are compared with the
eval.jsonl committed in the host repo; the script stops if they differ.

Outputs (under --out)
  train_audio/train.jsonl + train_audio/audio/*.flac   audio-train split (speaker-disjoint from eval)
  text/train.jsonl          MASSIVE 1.1 ko-KR `train`
  text/dev.jsonl            MASSIVE 1.1 ko-KR `dev` minus eval IDs
  text/train_<locale>.jsonl MASSIVE 1.1 `train` of other locales (optional)
Eval gold text/labels are never written anywhere by this script.
"""
import argparse
import io
import json
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
MASSIVE_URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
PARQUETS = ["ko-KR/validation-00000-of-00002.parquet", "ko-KR/validation-00001-of-00002.parquet"]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="clone of gitminseung/cascade-vs-direct-slu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra_langs", default="en-US,ja-JP,zh-CN")
    ap.add_argument("--keep_parquet", action="store_true")
    args = ap.parse_args()
    repo, out = Path(args.repo), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    from sklearn.model_selection import GroupShuffleSplit

    dl = out / "dl"
    paths = [hf_hub_download("FBK-MT/Speech-MASSIVE", f, repo_type="dataset", local_dir=str(dl))
             for f in PARQUETS]

    # pass 1: metadata only, in dataset order (shard 0 then shard 1)
    meta = []
    for p in paths:
        t = pq.read_table(p, columns=["id", "speaker_id", "utt", "intent_str", "scenario_str"])
        meta.extend(t.to_pylist())
    print("validation rows:", len(meta))
    groups = np.array([str(m["speaker_id"]) for m in meta])
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    tr_idx, ev_idx = next(gss.split(np.arange(len(meta)), groups=groups))

    host_eval = read_jsonl(repo / "data" / "eval" / "eval.jsonl")
    host_ids = [r["id"] for r in host_eval]
    my_ids = [str(meta[int(i)]["id"]) for i in ev_idx]
    assert my_ids == host_ids, "eval split differs from the host repo"
    eval_ids = set(host_ids)
    tr_set = set(int(i) for i in tr_idx)
    tr_spk = {groups[i] for i in tr_idx}
    ev_spk = {groups[i] for i in ev_idx}
    assert not (tr_spk & ev_spk)
    print(f"split reproduced: eval {len(ev_idx)} utt / {len(ev_spk)} spk, "
          f"audio-train {len(tr_idx)} utt / {len(tr_spk)} spk")

    # pass 2: write audio-train FLACs only (eval audio is taken from the host repo)
    adir = out / "train_audio" / "audio"
    adir.mkdir(parents=True, exist_ok=True)
    rows, k = {}, 0
    first_ev = int(ev_idx[0])
    seen_sr = set()

    def decode(b):
        # same steps as datasets<4 Audio(sampling_rate=16000, mono=True): mono mix, then soxr_hq resample
        wav, sr = sf.read(io.BytesIO(b), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        seen_sr.add(sr)
        if sr != SR:
            import soxr
            wav = soxr.resample(wav, sr, SR, quality="HQ").astype(np.float32)
        return wav
    for p in paths:
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=32, columns=["id", "audio"]):
            for ex in batch.to_pylist():
                if k in tr_set or k == first_ev:
                    wav = decode(ex["audio"]["bytes"])
                    m = meta[k]
                if k == first_ev:
                    # waveform check only (no labels): my decoding vs the FLAC the host committed
                    ref, _ = sf.read(repo / "data" / "eval" / "audio" / f"{m['id']}.flac", dtype="float32")
                    n = min(len(ref), len(wav))
                    print(f"decode check on eval id {m['id']}: len {len(wav)} vs {len(ref)}, "
                          f"max|diff| {float(np.abs(ref[:n] - wav[:n]).max()):.5f}")
                if k in tr_set:
                    assert str(m["id"]) == str(ex["id"])
                    rel = f"train_audio/audio/{m['id']}.flac"
                    sf.write(out / rel, wav, SR, format="FLAC")
                    rows[k] = {"id": str(m["id"]), "audio": rel, "utt": m["utt"],
                               "intent": m["intent_str"], "scenario": m["scenario_str"],
                               "speaker": str(m["speaker_id"]), "duration": round(len(wav) / SR, 3)}
                k += 1
    train_rows = [rows[int(i)] for i in tr_idx]
    print("source sampling rates:", seen_sr)
    write_jsonl(out / "train_audio" / "train.jsonl", train_rows)

    # MASSIVE 1.1 text
    print("downloading MASSIVE 1.1 ...")
    raw = urllib.request.urlopen(MASSIVE_URL).read()
    langs = ["ko-KR"] + [l for l in args.extra_langs.split(",") if l]
    text = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        for m in tar.getmembers():
            for l in langs:
                if m.name.endswith(f"{l}.jsonl"):
                    lines = tar.extractfile(m).read().decode("utf-8").splitlines()
                    text[l] = [json.loads(x) for x in lines if x.strip()]
    ko = text["ko-KR"]
    tr_text = [{"id": r["id"], "utt": r["utt"], "intent": r["intent"]} for r in ko if r["partition"] == "train"]
    dev_text = [{"id": r["id"], "utt": r["utt"], "intent": r["intent"]}
                for r in ko if r["partition"] == "dev" and r["id"] not in eval_ids]
    write_jsonl(out / "text" / "train.jsonl", tr_text)
    write_jsonl(out / "text" / "dev.jsonl", dev_text)
    labels = sorted({r["intent"] for r in tr_text})
    host_labels = json.load(open(repo / "data" / "labels.json", encoding="utf-8"))
    assert labels == host_labels and len(labels) == 60
    assert not ({r["id"] for r in tr_text} & eval_ids)
    assert {r["id"] for r in dev_text} == {r["id"] for r in train_rows}, "text-dev != audio-train ids"
    for l in langs[1:]:
        rows_l = [{"id": r["id"], "utt": r["utt"], "intent": r["intent"]}
                  for r in text[l] if r["partition"] == "train"]
        assert not ({r["id"] for r in rows_l} & eval_ids)
        assert not ({r["id"] for r in rows_l} & {r["id"] for r in dev_text})
        write_jsonl(out / "text" / f"train_{l}.jsonl", rows_l)
        print(f"  {l} train {len(rows_l)}")
    print(f"text train {len(tr_text)} | text dev (eval ids removed) {len(dev_text)} | labels {len(labels)}")

    if not args.keep_parquet:
        import shutil
        shutil.rmtree(dl, ignore_errors=True)
    print("[done]")


if __name__ == "__main__":
    main()
