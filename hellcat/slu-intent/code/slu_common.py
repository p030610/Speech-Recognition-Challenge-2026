"""Shared helpers (Hellcat entry for the Cascade-vs-Direct Korean SLU challenge)."""
import json
import os
import re
from pathlib import Path

SR = 16000
GPU_FRACTION = min(0.25, float(os.environ.get("SLU_GPU_FRAC", "0.25")))


def cap_gpu():
    """Shared GPU: every process caps its own memory first.

    SLU_MIN_FREE_GIB=<n> additionally makes the process wait (SLU_MAX_WAIT_S, default 20 min) until
    at least n GiB of GPU memory are free; if that never happens the process exits without starting.
    """
    import time
    import torch
    if not torch.cuda.is_available():
        return
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION)
    need = float(os.environ.get("SLU_MIN_FREE_GIB", "0"))
    t0 = time.time()
    while need > 0:
        free = torch.cuda.mem_get_info()[0] / 2**30
        if free >= need:
            print(f"[gpu] free {free:.1f} GiB (wanted {need}), cap {GPU_FRACTION}", flush=True)
            break
        if time.time() - t0 > float(os.environ.get("SLU_MAX_WAIT_S", "1200")):
            raise SystemExit(f"[gpu] only {free:.1f} GiB free after waiting (wanted {need}); not starting")
        time.sleep(10)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# identical to normalize_text() in the host repo's common.py
_PUNCT = re.compile(r"[\.,\?\!~\"'“”‘’…·:;()\[\]{}<>-]")


def normalize_text(s: str) -> str:
    s = _PUNCT.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_audio(path):
    import soundfile as sf
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    assert sr == SR, f"expected {SR} Hz, got {sr} ({path})"
    return wav


class WhisperASR:
    """Same decoding call as the host baseline (language=ko, greedy, fp16)."""

    def __init__(self, model_id="openai/whisper-large-v3-turbo", device="cuda"):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.torch = torch
        self.device = device
        self.proc = WhisperProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.float16).to(device).eval()

    def transcribe(self, wavs):
        torch = self.torch
        with torch.no_grad():
            feats = self.proc(wavs, sampling_rate=SR, return_tensors="pt").input_features
            feats = feats.to(self.device, torch.float16)
            ids = self.model.generate(feats, language="ko", task="transcribe", max_new_tokens=128)
        return [t.strip() for t in self.proc.batch_decode(ids, skip_special_tokens=True)]


class QwenASR:
    """Qwen3-ASR (pip install qwen-asr), language fixed to Korean, no context prompt."""

    def __init__(self, model_id="Qwen/Qwen3-ASR-1.7B", device="cuda:0", bs=16):
        import torch
        from qwen_asr import Qwen3ASRModel
        self.model = Qwen3ASRModel.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map=device,
            max_inference_batch_size=bs, max_new_tokens=128)

    def transcribe(self, wavs):
        res = self.model.transcribe(audio=[(w, SR) for w in wavs], language=["Korean"] * len(wavs))
        return [r.text.strip() for r in res]


def make_asr(name):
    if name == "turbo":
        return WhisperASR("openai/whisper-large-v3-turbo")
    if name == "largev3":
        return WhisperASR("openai/whisper-large-v3")
    if name == "qwen":
        return QwenASR()
    raise ValueError(name)
