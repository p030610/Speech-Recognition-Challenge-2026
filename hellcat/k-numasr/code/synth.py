"""Hellcat / K-NumASR: speak the training sentences (spoken form) with local TTS systems.

  envs/qwen  python synth.py qwen   --text syn_text.csv --out syn_audio
  envs/coqui python synth.py xtts   --text syn_text.csv --out syn_audio
  envs/coqui python synth.py mms    --text syn_text.csv --out syn_audio
Rows are split between engines by id (qwen 50 %, xtts 30 %, mms 20 %). Voice references for cloning are Zeroth-Korean
utterances (prompt_cat/<split>/<speaker>.wav with their transcripts). Output: 16 kHz wav per id + <engine>_done.csv.
"""
import argparse, csv, os, random, sys, time

import numpy as np
import soundfile as sf
import torch

KDF = r"hellcat_data\t17v2\work\kdf_data"
SR = 16000


def resample(x, a, b):
    from math import gcd
    from scipy.signal import resample_poly
    if a == b:
        return np.asarray(x, np.float32)
    g = gcd(int(a), int(b))
    return resample_poly(np.asarray(x, np.float64), int(b) // g, int(a) // g).astype(np.float32)


def engine_of(i):
    k = i % 10
    return "qwen" if k < 5 else ("xtts" if k < 8 else "mms")


def voices():
    man = list(csv.DictReader(open(os.path.join(KDF, "manifest.csv"), encoding="utf-8")))
    out = []
    for split in ("train", "dev", "eval"):
        d = os.path.join(KDF, "prompt_cat", split)
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            spk = f[:-4]
            txt = " ".join(r["text"] for r in man if r["role"] == "prompt" and r["split"] == split and r["speaker"] == spk)
            out.append((spk, os.path.join(d, f), txt))
    return out


def save(path, y, sr):
    y = resample(np.asarray(y, np.float32), sr, SR)
    y = 0.9 * y / (np.abs(y).max() + 1e-9)
    sf.write(path, y, SR, subtype="PCM_16")
    return len(y) / SR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", choices=["qwen", "xtts", "mms"])
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rows = [r for i, r in enumerate(csv.DictReader(open(a.text, encoding="utf-8"))) if engine_of(i) == a.engine]
    os.makedirs(a.out, exist_ok=True)
    V = voices()
    rng = random.Random(a.seed)
    for r in rows:
        r["voice"] = rng.randrange(len(V))
    todo = [r for r in rows if not os.path.exists(os.path.join(a.out, r["id"] + ".wav"))]
    print("%s: %d rows, %d to do, %d reference voices" % (a.engine, len(rows), len(todo), len(V)), flush=True)
    done, t0, fails = [], time.time(), 0
    if a.engine == "qwen":
        sys.path.insert(0, r"hellcat_data\t17v2\work\shims")
        from qwen_tts import Qwen3TTSModel
        m = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0", dtype=torch.bfloat16)
        by = {}
        for r in todo:
            by.setdefault(r["voice"], []).append(r)
        for vi, rs in by.items():
            spk, wav, txt = V[vi]
            ref, sr = sf.read(wav, dtype="float32")
            prompt = m.create_voice_clone_prompt(ref_audio=(ref, sr), ref_text=txt, x_vector_only_mode=False)
            for i in range(0, len(rs), a.batch):
                ch = rs[i:i + a.batch]
                torch.manual_seed(a.seed + i + vi)
                try:
                    wavs, osr = m.generate_voice_clone(text=[r["spoken"] for r in ch], language=["Korean"] * len(ch), voice_clone_prompt=prompt, max_new_tokens=240)
                except Exception as e:  # noqa: BLE001
                    fails += len(ch)
                    print("fail", repr(e)[:100], flush=True)
                    continue
                for r, w in zip(ch, wavs):
                    dur = len(w) / osr
                    if dur > 18:
                        fails += 1
                        continue
                    save(os.path.join(a.out, r["id"] + ".wav"), w, osr)
                    done.append({"id": r["id"], "engine": "qwen3-tts", "voice": "zeroth-" + spk})
            print("  %d/%d (%.0f s)" % (len(done), len(todo), time.time() - t0), flush=True)
    elif a.engine == "xtts":
        os.environ["COQUI_TOS_AGREED"] = "1"
        from TTS.api import TTS
        tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")
        for k, r in enumerate(todo):
            spk, wav, _ = V[r["voice"]]
            try:
                w = tts.tts(text=r["spoken"], speaker_wav=wav, language="ko")
            except Exception as e:  # noqa: BLE001
                fails += 1
                continue
            save(os.path.join(a.out, r["id"] + ".wav"), w, 24000)
            done.append({"id": r["id"], "engine": "xtts-v2", "voice": "zeroth-" + spk})
            if k % 100 == 0:
                print("  %d/%d (%.0f s)" % (k, len(todo), time.time() - t0), flush=True)
    else:
        import uroman as ur
        from transformers import VitsModel, VitsTokenizer
        tok = VitsTokenizer.from_pretrained("facebook/mms-tts-kor")
        m = VitsModel.from_pretrained("facebook/mms-tts-kor").to("cuda").eval()
        rom = ur.Uroman()
        for k, r in enumerate(todo):
            torch.manual_seed(a.seed + k)
            m.speaking_rate = rng.choice([0.9, 1.0, 1.0, 1.1, 1.2])
            with torch.inference_mode():
                y = m(**tok(rom.romanize_string(r["spoken"], lcode="kor"), return_tensors="pt").to("cuda")).waveform.squeeze().cpu().numpy()
            save(os.path.join(a.out, r["id"] + ".wav"), y, m.config.sampling_rate)
            done.append({"id": r["id"], "engine": "mms-tts-kor", "voice": "mms"})
    with open(os.path.join(a.out, "%s_done.csv" % a.engine), "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "engine", "voice"])
        if f.tell() == 0:
            w.writeheader()
        w.writerows(done)
    print("EXIT %s: %d new files, %d failed, %.0f s" % (a.engine, len(done), fails, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
