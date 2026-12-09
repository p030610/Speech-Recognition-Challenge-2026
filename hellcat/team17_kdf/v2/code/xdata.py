"""Hellcat / KDF v2: extra training material, processed exactly like the organizers' grid (v2/common.py).

  real  : more human speech -> x/real/<set>/<id>.wav (their standardize()) + x/src/<set>/<id>.wav (the crop with margins)
            kt    the challenge TRAIN human samples (manifest.csv, split train)
            kd    the challenge DEV human samples (monitoring only)
            zx    other utterances of the Zeroth TRAIN speakers (never dev/eval speakers)
            libri LibriSpeech train-clean-100
            kss   KSS (one Korean studio speaker)
  fake  : copy-synthesis of those crops through public codecs / vocoders -> x/fake/<gen>/<set>/<id>.wav
          (none of the five challenge generators, nothing from Qwen3-TTS, no FLEURS, no eval audio)

  python xdata.py real --sets kt kd zx libri kss
  python xdata.py fake --sets kt kd zx libri kss --k 4
"""
import argparse, csv, glob, hashlib, inspect, io, os, sys

import numpy as np
import soundfile as sf
import torch

WORK = os.environ.get("KDF_WORK", r"hellcat_data\t17v2\work")
sys.path.insert(0, WORK)
from common import CROP, SR, align_to, crop_start, load_wav, read_csv, resample, save_wav, speech_bounds, standardize, write_csv  # noqa: E402

D = os.path.join(WORK, "kdf_data")
X = os.environ.get("KDF_X", r"hellcat_data\t17v2\x")
HUB = r"hellcat_data\t17v2\hf\hub"
LIBRI = r"hellcat_data\t06_tw\hf\hub\datasets--openslr--librispeech_asr\snapshots\*\clean\train.100\*.parquet"
MARGIN = 4000
DEV = "cuda"
FIELDS = ["set", "id", "speaker", "off"]


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


def decode(b):
    x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    return resample(x, sr, SR) if sr != SR else x


def put(name, uid, spk, x, bounds=None):
    start = crop_start(uid, bounds or speech_bounds(x), 2026)
    if start is None:
        return None
    lo, hi = max(0, start - MARGIN), min(len(x), start + CROP + MARGIN)
    p = os.path.join(X, "src", name, uid + ".wav")
    save_wav(p, x[lo:hi])
    save_wav(os.path.join(X, "real", name, uid + ".wav"), standardize(load_wav(p), start - lo))
    return {"set": name, "id": uid, "speaker": spk, "off": start - lo}


def parquet_rows(pattern, cols):
    import pyarrow.parquet as pq
    for f in sorted(glob.glob(pattern)):
        pf = pq.ParquetFile(f)
        for g in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(g, columns=cols).to_pylist()
            for r in t:
                yield r


def real(a):
    man = read_csv(os.path.join(D, "manifest.csv"))
    for name in a.sets:
        rows = []
        if name in ("kt", "kd"):
            for r in man:
                if r["role"] == "sample" and r["split"] == {"kt": "train", "kd": "dev"}[name]:
                    q = put(name, r["utt_id"], r["speaker"], load_wav(os.path.join(D, r["path"])), (int(r["b_start"]), int(r["b_end"])))
                    if q:
                        rows.append(q)
        elif name == "zx":
            train_spk = {r["speaker"] for r in man if r["split"] == "train"}
            assert not train_spk & {r["speaker"] for r in man if r["split"] != "train"}
            used, per = {r["utt_id"] for r in man}, {}
            import pyarrow.parquet as pq
            files = sorted(glob.glob(os.path.join(HUB, "datasets--kresnik--zeroth_korean", "snapshots", "*", "data", "train-*.parquet")))
            want = {}
            for f in files:   # pass 1: ids only
                pf = pq.ParquetFile(f)
                for g in range(pf.metadata.num_row_groups):
                    t = pf.read_row_group(g, columns=["id", "speaker_id"])
                    for k, (uid, spk) in enumerate(zip(t.column("id").to_pylist(), t.column("speaker_id").to_pylist())):
                        if str(spk) in train_spk and uid not in used:
                            per.setdefault(str(spk), []).append((h(uid), uid, f, g, k))
            for spk, lst in per.items():
                for _, uid, f, g, k in sorted(lst)[: a.per_spk]:
                    want.setdefault((f, g), {})[k] = (uid, spk)
            for (f, g), ks in sorted(want.items()):
                t = pq.ParquetFile(f).read_row_group(g, columns=["audio"]).column("audio")
                for k, (uid, spk) in ks.items():
                    q = put(name, uid, spk, decode(t[k].as_py()["bytes"]))
                    if q:
                        rows.append(q)
        elif name == "libri":
            for i, r in enumerate(parquet_rows(LIBRI, ["id", "speaker_id", "audio"])):
                if i % a.libri_step == 0:
                    q = put(name, "ls" + r["id"], "ls%s" % r["speaker_id"], decode(r["audio"]["bytes"]))
                    if q:
                        rows.append(q)
        elif name == "kss":
            pat = os.path.join(HUB, "datasets--Bingsu--KSS_Dataset", "snapshots", "*", "data", "*.parquet")
            for i, r in enumerate(parquet_rows(pat, ["audio"])):
                if i % a.kss_step == 0:
                    q = put(name, "kss%05d" % i, "kss", decode(r["audio"]["bytes"]))
                    if q:
                        rows.append(q)
        write_csv(os.path.join(X, name + ".csv"), rows, FIELDS)
        print("%s: %d clips, %d speakers" % (name, len(rows), len({r["speaker"] for r in rows})), flush=True)


# ---------- generators: 16 kHz numpy in -> 16 kHz numpy out ----------
def g_hifigan_t5():
    from transformers import SpeechT5FeatureExtractor, SpeechT5HifiGan
    fe = SpeechT5FeatureExtractor.from_pretrained("microsoft/speecht5_tts")
    voc = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").to(DEV).eval()

    def run(x):
        mel = fe(audio_target=x, sampling_rate=16000, return_tensors="pt").input_values.to(DEV)
        with torch.inference_mode():
            return voc(mel).squeeze().float().cpu().numpy()
    return run


def _sb_hifigan(source, sr, fmax=8000.0):
    def make():
        from speechbrain.inference.vocoders import HIFIGAN
        try:
            from speechbrain.lobes.models.HifiGAN import mel_spectogram as mel_fn
        except ImportError:
            from speechbrain.lobes.models.HifiGAN import mel_spectrogram as mel_fn
        hg = HIFIGAN.from_hparams(source=source, savedir=os.path.join(X, "sb", source.split("/")[-1]), run_opts={"device": DEV})

        def run(x):
            sig = torch.from_numpy(resample(x, SR, sr))
            kw = dict(sample_rate=sr, hop_length=256, win_length=1024, n_fft=1024, n_mels=80, f_min=0.0, f_max=fmax, power=1,
                      normalized=False, min_max_energy_norm=True, norm="slaney", mel_scale="slaney", compression=True, audio=sig)
            mel = mel_fn(**{k: v for k, v in kw.items() if k in inspect.signature(mel_fn).parameters})
            mel = mel[0] if isinstance(mel, tuple) else mel
            with torch.inference_mode():
                y = hg.decode_batch(mel.unsqueeze(0).to(DEV)).squeeze().float().cpu().numpy()
            return resample(y, sr, SR)
        return run
    return make


def _encodec(bandwidth):
    def make():
        from transformers import EncodecModel
        m = EncodecModel.from_pretrained("facebook/encodec_24khz").to(DEV).eval()

        def run(x):
            t = torch.from_numpy(resample(x, SR, 24000))[None, None].to(DEV)
            with torch.inference_mode():
                y = m(t, torch.ones_like(t[:, 0], dtype=torch.bool), bandwidth=bandwidth).audio_values
            return resample(y.squeeze().float().cpu().numpy(), 24000, SR)
        return run
    return make


def _dac(name, sr):
    def make():
        from transformers import DacModel
        m = DacModel.from_pretrained(name).to(DEV).eval()

        def run(x):
            t = torch.from_numpy(resample(x, SR, sr))[None, None].to(DEV)
            with torch.inference_mode():
                y = m(t).audio_values
            return resample(y.squeeze().float().cpu().numpy(), sr, SR)
        return run
    return make


def g_mimi():
    from transformers import MimiModel
    m = MimiModel.from_pretrained("kyutai/mimi").to(DEV).eval()

    def run(x):
        t = torch.from_numpy(resample(x, SR, 24000))[None, None].to(DEV)
        with torch.inference_mode():
            y = m(t).audio_values
        return resample(y.squeeze().float().cpu().numpy(), 24000, SR)
    return run


def _vocos_enc(bw_id):
    def make():
        from vocos import Vocos
        m = Vocos.from_pretrained("charactr/vocos-encodec-24khz").to(DEV).eval()

        def run(x):
            t = torch.from_numpy(resample(x, SR, 24000))[None].to(DEV)
            with torch.inference_mode():
                y = m(t, bandwidth_id=torch.tensor([bw_id], device=DEV))
            return resample(y.squeeze().float().cpu().numpy(), 24000, SR)
        return run
    return make


def g_univnet():
    from transformers import UnivNetFeatureExtractor, UnivNetModel
    fe = UnivNetFeatureExtractor.from_pretrained("dg845/univnet-dev")
    m = UnivNetModel.from_pretrained("dg845/univnet-dev").to(DEV).eval()

    def run(x):
        x24 = resample(x, SR, 24000)
        inp = fe(x24, sampling_rate=24000, pad_end=True, return_tensors="pt").to(DEV)
        with torch.inference_mode():
            y = m(**inp).waveforms
        return resample(y.squeeze().float().cpu().numpy()[:len(x24)], 24000, SR)
    return run


def g_snac():
    from snac import SNAC
    m = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to(DEV).eval()

    def run(x):
        x24 = resample(x, SR, 24000)
        with torch.inference_mode():
            y, _ = m(torch.from_numpy(x24)[None, None].to(DEV))
        return resample(y.squeeze().float().cpu().numpy()[:len(x24)], 24000, SR)
    return run


GENS = {
    "hifigan_t5": g_hifigan_t5,
    "sb_hifigan_16": _sb_hifigan("speechbrain/tts-hifigan-libritts-16kHz", 16000),
    "sb_hifigan_22": _sb_hifigan("speechbrain/tts-hifigan-libritts-22050Hz", 22050),
    "sb_hifigan_lj": _sb_hifigan("speechbrain/tts-hifigan-ljspeech", 22050),
    "encodec_3": _encodec(3.0), "encodec_6": _encodec(6.0), "encodec_12": _encodec(12.0), "encodec_24": _encodec(24.0),
    "dac_16": _dac("descript/dac_16khz", 16000), "dac_24": _dac("descript/dac_24khz", 24000), "dac_44": _dac("descript/dac_44khz", 44100),
    "mimi": g_mimi, "vocos_enc": _vocos_enc(2), "vocos_enc12": _vocos_enc(3), "univnet": g_univnet, "snac": g_snac,
}


def fake(a):
    gens = list(GENS) if a.gens == ["all"] else a.gens
    todo = {}
    for name in a.sets:
        for r in read_csv(os.path.join(X, name + ".csv")):
            ranked = sorted(list(GENS), key=lambda g: h(g + ":" + r["id"]))[: a.k]
            for g in ranked:
                if g in gens:
                    todo.setdefault(g, []).append(r)
    for g, rows in todo.items():
        rows = [r for r in rows if not os.path.exists(os.path.join(X, "fake", g, r["set"], r["id"] + ".wav"))]
        if not rows:
            continue
        try:
            run = GENS[g]()
        except Exception as e:  # noqa: BLE001
            print("[skip] %s: %s" % (g, repr(e)[:200]), flush=True)
            continue
        n, lags = 0, []
        for r in rows:
            src = load_wav(os.path.join(X, "src", r["set"], r["id"] + ".wav"))
            try:
                y, lag = align_to(np.asarray(run(src), np.float32), src)
            except Exception as e:  # noqa: BLE001
                print("[fail] %s %s %s" % (g, r["id"], repr(e)[:120]), flush=True)
                continue
            save_wav(os.path.join(X, "fake", g, r["set"], r["id"] + ".wav"), standardize(y, int(r["off"])))
            lags.append(lag)
            n += 1
            if n % 500 == 0:
                print("  %s %d/%d" % (g, n, len(rows)), flush=True)
        print("%s: %d new files, median lag %+.0f samples" % (g, n, np.median(lags) if lags else 0), flush=True)
        del run
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["real", "fake"])
    ap.add_argument("--sets", nargs="+", default=["kt", "kd", "zx", "libri", "kss"])
    ap.add_argument("--gens", nargs="+", default=["all"])
    ap.add_argument("--k", type=int, default=4, help="generators per clip")
    ap.add_argument("--per_spk", type=int, default=60)
    ap.add_argument("--libri_step", type=int, default=9)
    ap.add_argument("--kss_step", type=int, default=1)
    a = ap.parse_args()
    {"real": real, "fake": fake}[a.cmd](a)
