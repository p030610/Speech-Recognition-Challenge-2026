"""Hellcat / Tactical Whisper: how much does the organizers' score move with the random noise draw?

Runs the organizers' own evaluation functions (src/eval_metrics.py, src/preprocess.py, unmodified) N times on
clean validation[:50], each time with a fresh noise draw, and reports every WER/CER plus mean and spread.

  python tw_eval_multi.py <adapter_dir or "none"> <n_runs> <out.json>
"""
import json, os, random, sys
import numpy as np

UP = os.environ.get("TW_UPSTREAM", r"Speech-Challenge-2026")
sys.path.insert(0, UP)
import datasets
datasets.disable_caching()          # otherwise the first degraded copy is silently reused
from src.data_loader import load_speech_dataset
from src.eval_metrics import load_model_for_eval, run_evaluation
from src.preprocess import TacticalAudioDegrader


def main():
    ckpt = None if sys.argv[1] == "none" else sys.argv[1]
    n, out = int(sys.argv[2]), sys.argv[3]
    clean = load_speech_dataset("openslr/librispeech_asr", "clean", split="validation[:50]")
    model, processor = load_model_for_eval("openai/whisper-small", ckpt)
    runs = []
    for seed in range(n):
        random.seed(seed)
        np.random.seed(seed)
        noisy = TacticalAudioDegrader().transform_dataset(clean)
        scores, samples = run_evaluation(model=model, processor=processor, dataset=noisy, metrics=["wer", "cer"])
        runs.append({"seed": seed, **scores})
        print("RUN seed %d  WER %.2f%%  CER %.2f%%" % (seed, 100 * scores["wer"], 100 * scores["cer"]), flush=True)
        if seed == 0:
            first = samples
    w, c = np.array([r["wer"] for r in runs]), np.array([r["cer"] for r in runs])
    rep = {"adapter": ckpt, "runs": runs, "wer_mean": w.mean(), "wer_std": w.std(), "wer_min": w.min(), "wer_max": w.max(),
           "cer_mean": c.mean(), "cer_std": c.std(), "cer_min": c.min(), "cer_max": c.max(), "samples_seed0": first}
    json.dump(rep, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("=== %d runs | WER mean %.2f%% (min %.2f max %.2f sd %.2f) | CER mean %.2f%% (min %.2f max %.2f sd %.2f) ===" % (
        n, 100 * w.mean(), 100 * w.min(), 100 * w.max(), 100 * w.std(), 100 * c.mean(), 100 * c.min(), 100 * c.max(), 100 * c.std()))


if __name__ == "__main__":
    main()
