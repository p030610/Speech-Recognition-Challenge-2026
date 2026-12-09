"""Hellcat / KDF: extra bona fide speech from public corpora, processed exactly like the organizers' real files
(common.trim_bounds -> common.standardize: 50 ms inset, 20 ms fades, RMS -23 dB, 8 s cap, 16-bit PCM).

Sets (name: source, role)
  zx       : Zeroth-Korean TRAIN split, speakers of the KDF train split only        -> training
  fl_ko    : FLEURS ko_kr train                                                       -> training
  fl_xx    : FLEURS validation splits of other languages (speaker / device variety)   -> training
  libri    : LibriSpeech dev-clean, dev-other, test-other (English)                  -> training
  ood_ko   : FLEURS ko_kr validation + test                                           -> dev-only check on unseen speakers and devices
Never used: Zeroth-Korean TEST (the challenge Eval source) and KDF dev speakers.

Output: $KDF_ROOT/data/xreal/<set>/<id>.wav and $KDF_ROOT/data/xreal/<set>.csv
"""
import os, sys, io, random
import numpy as np

ROOT = os.environ.get("KDF_ROOT", "/workspace/kdf")
sys.path.insert(0, os.path.join(ROOT, "kdf-challenge"))
from common import SR, save_wav, read_csv, write_csv, trim_bounds, standardize

DATA = os.path.join(ROOT, "data")
OUT = os.path.join(DATA, "xreal")


def to16k(arr, sr):
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(-1)
    if sr != SR:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    return x.astype(np.float32)


def emit(name, it, limit):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    rows = []
    for k, (uid, x, spk) in enumerate(it):
        if len(rows) >= limit:
            break
        if len(x) < SR:            # shorter than 1 s
            continue
        y = standardize(x, trim_bounds(x))
        if len(y) < SR:
            continue
        p = os.path.join(d, uid + ".wav")
        save_wav(p, y)
        rows.append({"utt_id": uid, "path": os.path.relpath(p, DATA), "set": name, "speaker": spk})
    write_csv(os.path.join(OUT, name + ".csv"), rows, ["utt_id", "path", "set", "speaker"])
    print("=== %s: %d files, %d speakers ===" % (name, len(rows), len({r["speaker"] for r in rows})), flush=True)


def zeroth_train_extra(limit):
    from datasets import load_dataset
    P = read_csv(os.path.join(DATA, "protocol.csv"))
    train_spk = {r["speaker"] for r in P if r["split"] == "train"}
    dev_spk = {r["speaker"] for r in P if r["split"] == "dev"}
    ds = load_dataset("kresnik/zeroth_korean", split="train")
    meta = ds.remove_columns("audio")
    key = "speaker_id" if "speaker_id" in meta.column_names else [c for c in meta.column_names if "speaker" in c][0]
    idx = [i for i in range(len(meta)) if str(meta[i][key]) in train_spk and str(meta[i][key]) not in dev_spk]
    random.Random(0).shuffle(idx)
    print("zeroth train: %d utterances of %d KDF-train speakers" % (len(idx), len(train_spk)), flush=True)
    for i in idx:
        ex = ds[int(i)]
        yield "zx_%05d" % i, to16k(ex["audio"]["array"], ex["audio"]["sampling_rate"]), "z" + str(ex[key])


def fleurs(lang, splits, prefix):
    from datasets import load_dataset
    for sp in splits:
        ds = load_dataset("google/fleurs", lang, split=sp, trust_remote_code=True)
        order = list(range(len(ds)))
        random.Random(0).shuffle(order)
        for i in order:
            ex = ds[int(i)]
            yield "%s_%s_%s_%05d" % (prefix, lang, sp[:2], i), to16k(ex["audio"]["array"], ex["audio"]["sampling_rate"]), "%s_%s" % (lang, ex.get("gender", "x"))


def librispeech(parts):
    """LibriSpeech subsets from openslr.org (CC BY 4.0): English read speech, many speakers and recording set-ups."""
    import subprocess, glob, soundfile as sf
    dl = os.path.join(ROOT, "dl")
    os.makedirs(dl, exist_ok=True)
    files = []
    for part in parts:
        if not os.path.isdir(os.path.join(dl, "LibriSpeech", part)):
            tar = os.path.join(dl, part + ".tar.gz")
            subprocess.run(["curl", "-sL", "-o", tar, "https://www.openslr.org/resources/12/%s.tar.gz" % part], check=True)
            subprocess.run(["tar", "-xzf", tar, "-C", dl], check=True)
            os.remove(tar)
        files += sorted(glob.glob(os.path.join(dl, "LibriSpeech", part, "*", "*", "*.flac")))
    random.Random(0).shuffle(files)
    for f in files:
        x, sr = sf.read(f, dtype="float32")
        yield "ls_" + os.path.basename(f)[:-5].replace("-", "_"), to16k(x, sr), "ls" + os.path.basename(f).split("-")[0]


if __name__ == "__main__":
    todo = sys.argv[1:] or ["zx", "fl_ko", "ood_ko", "fl_xx"]
    if "ood_ko" in todo:
        emit("ood_ko", fleurs("ko_kr", ["validation", "test"], "ood"), 600)
    if "zx" in todo:
        emit("zx", zeroth_train_extra(1500), 1500)
    if "fl_ko" in todo:
        emit("fl_ko", fleurs("ko_kr", ["train"], "fl"), 1500)
    if "libri" in todo:
        emit("libri", librispeech(["dev-clean", "dev-other", "test-other"]), 3000)
    if "fl_xx" in todo:
        def multi():
            for lang in ("en_us", "ja_jp", "cmn_hans_cn", "es_419", "de_de", "fr_fr", "ru_ru", "hi_in", "vi_vn", "id_id"):
                n = 0
                for item in fleurs(lang, ["validation"], "fl"):
                    yield item
                    n += 1
                    if n >= 250:
                        break
        emit("fl_xx", multi(), 2500)
