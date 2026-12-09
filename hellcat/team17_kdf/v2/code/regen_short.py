"""Hellcat / KDF v2: the organizers' dev grid keeps 174 utterances. XTTS-v2 and Qwen3-TTS sample at random, so a few of
MY copies of those utterances came out shorter than the 4.04 s crop. Draw them again (same call as v2/data/make_gen*.py,
another random draw) until the crop fits, so my dev grid has the same utterances as theirs.

  envs/coqui python regen_short.py xtts_v2 <split> <utt_id> ...
  envs/qwen  python regen_short.py qwen3_tts <split> <utt_id> ...
"""
import os, sys

import numpy as np
import torch

WORK = os.environ.get("KDF_WORK", r"hellcat_data\t17v2\work")
sys.path.insert(0, os.path.join(WORK, "shims"))
sys.path.insert(0, WORK)
from common import SR, crop_start, load_wav, read_csv, resample, save_wav, speech_bounds  # noqa: E402

D = os.path.join(WORK, "kdf_data")
system, split, ids = sys.argv[1], sys.argv[2], sys.argv[3:]
man = read_csv(os.path.join(D, "manifest.csv"))
rows = [r for r in man if r["utt_id"] in ids]
TRIES = 12


def ok(uid, x):
    return crop_start(uid, speech_bounds(x), 2026) is not None


if system == "xtts_v2":
    from TTS.api import TTS
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cuda")
    for r in rows:
        out = os.path.join(D, "gen", system, split, r["utt_id"] + ".wav")
        ref = os.path.join(D, "prompt_cat", split, r["speaker"] + ".wav")
        for t in range(TRIES):
            tmp = out + ".tmp.wav"
            tts.tts_to_file(text=r["text"], speaker_wav=ref, language="ko", file_path=tmp)
            x = load_wav(tmp)
            os.remove(tmp)
            if ok(r["utt_id"], x):
                save_wav(out, x)
                print("REGEN ok %s %s try %d len %.2f s" % (system, r["utt_id"], t + 1, len(x) / SR), flush=True)
                break
        else:
            print("REGEN FAILED %s %s" % (system, r["utt_id"]), flush=True)
else:
    from qwen_tts import Qwen3TTSModel
    model = Qwen3TTSModel.from_pretrained("Qwen/Qwen3-TTS-12Hz-1.7B-Base", device_map="cuda:0", dtype=torch.bfloat16)
    for r in rows:
        out = os.path.join(D, "gen", system, split, r["utt_id"] + ".wav")
        pr = [q for q in man if q["role"] == "prompt" and q["split"] == split and q["speaker"] == r["speaker"]]
        gap = np.zeros(int(0.3 * SR), np.float32)
        ref = np.concatenate(sum([[load_wav(os.path.join(D, q["path"])), gap] for q in pr], []))
        ref = 0.9 * ref / (np.abs(ref).max() + 1e-9)
        prompt = model.create_voice_clone_prompt(ref_audio=(ref, SR), ref_text=" ".join(q["text"] for q in pr), x_vector_only_mode=False)
        for t in range(TRIES):
            torch.manual_seed(5000 + t)
            wavs, sr = model.generate_voice_clone(text=[r["text"]], language=["Korean"], voice_clone_prompt=prompt, max_new_tokens=360)
            y = resample(np.asarray(wavs[0], np.float32), sr, SR)
            y = 0.9 * y / (np.abs(y).max() + 1e-9)
            if len(y) / SR <= 25.0 and ok(r["utt_id"], y):
                save_wav(out, y)
                print("REGEN ok %s %s try %d len %.2f s" % (system, r["utt_id"], t + 1, len(y) / SR), flush=True)
                break
        else:
            print("REGEN FAILED %s %s" % (system, r["utt_id"]), flush=True)
