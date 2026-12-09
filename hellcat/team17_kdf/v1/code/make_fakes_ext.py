"""Hellcat / KDF: extra copy-synthesis training data from public vocoders and codecs (never BigVGAN).

The organizers' archive has processed audio only (proc/real/<split>/*.wav), so every extra fake is made from
the processed real file:  real 16 kHz -> generator's rate -> generator -> 16 kHz (librosa, as the organizers do)
-> time-align to the real file (common.align_to) -> same length -> same RMS normalisation (common.rms_normalize).

Only the train and dev splits are touched. Eval files are never read here.

  python make_fakes_ext.py --gens all --splits train dev
Output: $KDF_ROOT/data/ext/<gen>/<split>/<gen>_<utt_id>.wav
"""
import argparse, inspect, os, sys, time, traceback
import numpy as np
import torch

ROOT = os.environ.get("KDF_ROOT", "/workspace/kdf")
sys.path.insert(0, os.path.join(ROOT, "kdf-challenge"))
from common import SR, load_wav, save_wav, read_csv, align_to, rms_normalize  # organizers' helpers
import librosa

DATA = os.path.join(ROOT, "data")
DEV = "cuda"


def rs(x, a, b):
    return x if a == b else librosa.resample(x, orig_sr=a, target_sr=b)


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
            from speechbrain.lobes.models.HifiGAN import mel_spectrogram as mel_fn
        except ImportError:  # older SpeechBrain spelling
            from speechbrain.lobes.models.FastSpeech2 import mel_spectogram as mel_fn
        hg = HIFIGAN.from_hparams(source=source, savedir=os.path.join(ROOT, "sb", source.split("/")[-1]), run_opts={"device": DEV})

        def run(x):
            sig = torch.from_numpy(rs(x, SR, sr))
            kw = dict(sample_rate=sr, hop_length=256, win_length=1024, n_fft=1024, n_mels=80, f_min=0.0, f_max=fmax, power=1,
                      normalized=False, min_max_energy_norm=True, norm="slaney", mel_scale="slaney", compression=True, audio=sig)
            mel = mel_fn(**{k: v for k, v in kw.items() if k in inspect.signature(mel_fn).parameters})
            mel = mel[0] if isinstance(mel, tuple) else mel
            with torch.inference_mode():
                y = hg.decode_batch(mel.unsqueeze(0).to(DEV)).squeeze().float().cpu().numpy()
            return rs(y, sr, SR)
        return run
    return make


def _encodec(bandwidth):
    def make():
        from transformers import EncodecModel
        m = EncodecModel.from_pretrained("facebook/encodec_24khz").to(DEV).eval()

        def run(x):
            t = torch.from_numpy(rs(x, SR, 24000))[None, None].to(DEV)
            with torch.inference_mode():
                y = m(t, torch.ones_like(t[:, 0], dtype=torch.bool), bandwidth=bandwidth).audio_values
            return rs(y.squeeze().float().cpu().numpy(), 24000, SR)
        return run
    return make


def _dac(name, sr):
    def make():
        from transformers import DacModel
        m = DacModel.from_pretrained(name).to(DEV).eval()

        def run(x):
            t = torch.from_numpy(rs(x, SR, sr))[None, None].to(DEV)
            with torch.inference_mode():
                y = m(t).audio_values
            return rs(y.squeeze().float().cpu().numpy(), sr, SR)
        return run
    return make


def g_mimi():
    from transformers import MimiModel
    m = MimiModel.from_pretrained("kyutai/mimi").to(DEV).eval()

    def run(x):
        t = torch.from_numpy(rs(x, SR, 24000))[None, None].to(DEV)
        with torch.inference_mode():
            y = m(t).audio_values
        return rs(y.squeeze().float().cpu().numpy(), 24000, SR)
    return run


def _vocos_enc(bw_id):
    def make():
        from vocos import Vocos
        m = Vocos.from_pretrained("charactr/vocos-encodec-24khz").to(DEV).eval()

        def run(x):
            t = torch.from_numpy(rs(x, SR, 24000))[None].to(DEV)
            with torch.inference_mode():
                y = m(t, bandwidth_id=torch.tensor([bw_id], device=DEV))
            return rs(y.squeeze().float().cpu().numpy(), 24000, SR)
        return run
    return make


def g_griffinlim():
    import torchaudio
    win = torch.hann_window(1024, device=DEV)
    gl = torchaudio.transforms.GriffinLim(n_fft=1024, hop_length=256, n_iter=32, power=1.0).to(DEV)

    def run(x):
        t = torch.from_numpy(x).to(DEV)
        mag = torch.stft(t, 1024, 256, window=win, return_complex=True).abs()
        return gl(mag).float().cpu().numpy()
    return run


def g_univnet():
    from transformers import UnivNetFeatureExtractor, UnivNetModel
    fe = UnivNetFeatureExtractor.from_pretrained("dg845/univnet-dev")
    m = UnivNetModel.from_pretrained("dg845/univnet-dev").to(DEV).eval()

    def run(x):
        x24 = rs(x, SR, 24000)
        inp = fe(x24, sampling_rate=24000, pad_end=True, return_tensors="pt").to(DEV)
        with torch.inference_mode():
            y = m(**inp).waveforms
        return rs(y.squeeze().float().cpu().numpy()[:len(x24)], 24000, SR)
    return run


def g_snac():
    from snac import SNAC
    m = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to(DEV).eval()

    def run(x):
        x24 = rs(x, SR, 24000)
        with torch.inference_mode():
            y, _ = m(torch.from_numpy(x24)[None, None].to(DEV))
        return rs(y.squeeze().float().cpu().numpy()[:len(x24)], 24000, SR)
    return run


def _pwg(tag):
    """Pretrained vocoders of kan-bayashi/ParallelWaveGAN (Parallel WaveGAN, MelGAN variants, HiFi-GAN)."""
    def make():
        import yaml
        from parallel_wavegan.utils import download_pretrained_model, load_model
        from parallel_wavegan.bin.preprocess import logmelfilterbank
        ck = download_pretrained_model(tag, os.path.join(ROOT, "pwg"))
        cfg = yaml.load(open(os.path.join(os.path.dirname(ck), "config.yml")), Loader=yaml.Loader)
        voc = load_model(ck, cfg).to(DEV).eval()
        voc.remove_weight_norm()
        sr = cfg["sampling_rate"]

        def run(x):
            xs = rs(x, SR, sr)
            mel = logmelfilterbank(xs, sampling_rate=sr, fft_size=cfg["fft_size"], hop_size=cfg["hop_size"], win_length=cfg["win_length"],
                                   window=cfg["window"], num_mels=cfg["num_mels"], fmin=cfg["fmin"], fmax=cfg["fmax"])
            with torch.inference_mode():
                y = voc.inference(torch.from_numpy(mel).float().to(DEV), normalize_before=True).view(-1)
            return rs(y.float().cpu().numpy()[:len(xs)], sr, SR)
        return run
    return make


GENS = {
    "hifigan_t5": g_hifigan_t5,                                                      # HiFi-GAN, 16 kHz (SpeechT5 vocoder)
    "sb_hifigan_16": _sb_hifigan("speechbrain/tts-hifigan-libritts-16kHz", 16000),   # HiFi-GAN V1, LibriTTS 16 kHz
    "sb_hifigan_22": _sb_hifigan("speechbrain/tts-hifigan-libritts-22050Hz", 22050),  # HiFi-GAN V1, LibriTTS 22.05 kHz
    "sb_hifigan_lj": _sb_hifigan("speechbrain/tts-hifigan-ljspeech", 22050),         # HiFi-GAN V1, LJSpeech 22.05 kHz
    "encodec_6": _encodec(6.0),                                                      # EnCodec 24 kHz, 6 kbps
    "encodec_24": _encodec(24.0),                                                    # EnCodec 24 kHz, 24 kbps
    "dac_16": _dac("descript/dac_16khz", 16000),                                     # Descript Audio Codec
    "dac_24": _dac("descript/dac_24khz", 24000),
    "dac_44": _dac("descript/dac_44khz", 44100),
    "mimi": g_mimi,                                                                  # Kyutai Mimi codec, 24 kHz
    "vocos_enc": _vocos_enc(2),                                                      # Vocos decoder on EnCodec tokens, 6 kbps
    "griffinlim": g_griffinlim,                                                      # classical phase reconstruction
    # ---- round 2 additions
    "univnet": g_univnet,                                                            # UnivNet, 24 kHz
    "snac": g_snac,                                                                  # SNAC codec, 24 kHz
    "encodec_3": _encodec(3.0),
    "encodec_12": _encodec(12.0),
    "vocos_enc12": _vocos_enc(3),                                                    # Vocos decoder on EnCodec tokens, 12 kbps
    "pwg_lj_pwg": _pwg("ljspeech_parallel_wavegan.v1"),
    "pwg_lj_mbmelgan": _pwg("ljspeech_multi_band_melgan.v2"),
    "pwg_lj_stylemelgan": _pwg("ljspeech_style_melgan.v1"),
    "pwg_lj_hifigan": _pwg("ljspeech_hifigan.v1"),
    "pwg_libri_pwg": _pwg("libritts_parallel_wavegan.v1.long"),
    "pwg_libri_hifigan": _pwg("libritts_hifigan.v1"),
    "pwg_vctk_pwg": _pwg("vctk_parallel_wavegan.v1.long"),
    "pwg_vctk_mbmelgan": _pwg("vctk_multi_band_melgan.v2"),
    "pwg_vctk_hifigan": _pwg("vctk_hifigan.v1"),
}
R2 = ["univnet", "snac", "encodec_3", "encodec_12", "vocos_enc12", "pwg_lj_pwg", "pwg_lj_mbmelgan", "pwg_lj_stylemelgan", "pwg_lj_hifigan",
      "pwg_libri_pwg", "pwg_libri_hifigan", "pwg_vctk_pwg", "pwg_vctk_mbmelgan", "pwg_vctk_hifigan"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", nargs="+", default=["all"])
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--xsets", nargs="*", default=[], help="extra corpora from prep_xreal.py instead of the KDF splits")
    ap.add_argument("--per_file", type=int, default=0, help="with --xsets: use this many generators per file (0 = all)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    assert "eval" not in a.splits, "eval files are not used for training data"
    gens = list(GENS) if a.gens == ["all"] else R2 if a.gens == ["r2"] else a.gens
    jobs = []  # (source wav, {generator: output path})
    if a.xsets:
        import random
        for name in a.xsets:
            for r in read_csv(os.path.join(DATA, "xreal", name + ".csv")):
                pick = gens if not a.per_file else random.Random(r["utt_id"]).sample(sorted(GENS), a.per_file)
                jobs.append((os.path.join(DATA, r["path"]),
                             {g: os.path.join(DATA, "xfake", g, name, "%s_%s.wav" % (g, r["utt_id"])) for g in pick if g in gens}))
    else:
        for r in read_csv(os.path.join(DATA, "protocol.csv")):
            if r["generator"] == "real" and r["split"] in a.splits:
                jobs.append((os.path.join(DATA, r["path"].replace("\\", "/")),
                             {g: os.path.join(DATA, "ext", g, r["split"], "%s_%s.wav" % (g, r["utt_id"])) for g in gens}))
    if a.limit:
        jobs = jobs[:a.limit]
    for g in gens:
        t0 = time.time()
        try:
            todo = [(src, outs[g]) for src, outs in jobs if g in outs and not os.path.exists(outs[g])]
            if not todo:
                print("=== %s: nothing to do ===" % g, flush=True)
                continue
            run = GENS[g]()
            lags = []
            for src, out in todo:
                x = load_wav(src)
                y = np.asarray(run(x), dtype=np.float32)
                y, lag = align_to(y, x)
                lags.append(lag)
                if len(y) < len(x):
                    y = np.concatenate([y, np.zeros(len(x) - len(y), np.float32)])
                y = rms_normalize(y[:len(x)])
                os.makedirs(os.path.dirname(out), exist_ok=True)
                save_wav(out, y)
            print("=== %s: %d new files, median lag %s, %.0fs ===" % (g, len(todo), np.median(lags), time.time() - t0), flush=True)
            del run
            torch.cuda.empty_cache()
        except Exception:
            traceback.print_exc()
            print("=== %s FAILED ===" % g, flush=True)


if __name__ == "__main__":
    main()
