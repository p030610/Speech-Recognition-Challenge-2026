"""Hellcat end-of-turn detector: Smart Turn v3.2 (audio) + Korean sentence-ending rules on an ASR transcript.

For every query inside a silence the detector combines three things

  1. audio  : Smart Turn v3.2 probability on the last 8 s (same inference as baselines/smart_turn.py)
  2. text   : SenseVoice-Small transcript of the speech before the silence, reduced to one of a few
              ending classes by ko_endings.classify (sentence-final / question / connective ...).
              The transcript cannot change during one silence, so it is computed once per silence.
  3. time   : how long the silence has lasted so far (given by the evaluator)

      z = ALPHA * logit(p_audio) + SCALE * level[text class] + BETA * min(silence_dur, CAP)
      p = sigmoid((z - Z0) / TAU)

Only past audio is used. Nothing is trained: the audio model and the ASR model are public
checkpoints used as they are, the text part is a rule table, and the four fusion numbers
(ALPHA, SCALE, BETA, CAP) were chosen on Ext-dev.

Run from the root of gimghoon/speech_leaderboard:

    python -m evaluator.run --detector /path/to/hellcat_eot/detector.py:HellcatEOT \
        --annotations data/ext_ko/annotations.jsonl --audio-dir data/ext_ko/audio \
        --out scores/hellcat/ext_ko.jsonl
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ko_endings  # noqa: E402

try:  # inside the leaderboard repository
    from evaluator.api import SAMPLE_RATE, Detector
except ImportError:  # stand-alone use
    SAMPLE_RATE = 16000

    class Detector:  # type: ignore[no-redef]
        name = "detector"
        max_audio_sec = None

        def reset(self) -> None:
            pass

ST_WINDOW_S = 8        # Smart Turn input window
ASR_WINDOW_S = 12      # speech before the silence that is transcribed

SMART_TURN_REPO = "pipecat-ai/smart-turn-v3"
SENSEVOICE_REPO = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"

# How strongly each ending class speaks for "the turn is over" (+) or "more is coming" (-).
# The order follows Korean grammar; the common multiplier SCALE was chosen on Ext-dev.
LEVELS = {
    "final_formal": 2.0,   # -습니다 / -ㅂ니다
    "final_q": 2.0,        # questions and requests
    "final_stmt": 1.0,     # other -요 sentence endings
    "weak_polite": -1.0,   # -는데요 / -거든요
    "cont_polite": -2.0,   # -고요, greetings, "말씀드릴게요"
    "nonfinal": -2.0,      # connectives, particles, fillers, bare nouns, digits
    "empty": -2.0,         # nothing recognised
}

# Fusion numbers chosen on Ext-dev (see README)
ALPHA = 0.5    # weight of the audio model (logit)
SCALE = 2.0    # weight of the text class
BETA = 4.0     # gain per second of silence
CAP = 1.5      # silence gain stops growing after this many seconds
# Fixed output scaling so that the useful range is spread over 0..1 (not tuned)
Z0, TAU = 4.0, 4.0


class HellcatEOT(Detector):
    name = "Hellcat SmartTurn+KoEnding"
    max_audio_sec = ASR_WINDOW_S

    def __init__(self, threads: int = 4, alpha: float = ALPHA, scale: float = SCALE, beta: float = BETA,
                 cap: float = CAP, smart_turn_onnx: str | None = None, sensevoice_dir: str | None = None,
                 debug_log: str | None = None):
        import onnxruntime as ort
        import sherpa_onnx
        from huggingface_hub import hf_hub_download
        from transformers import WhisperFeatureExtractor

        if smart_turn_onnx is None:
            smart_turn_onnx = hf_hub_download(SMART_TURN_REPO, "smart-turn-v3.2-cpu.onnx")
        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.st_session = ort.InferenceSession(smart_turn_onnx, sess_options=so, providers=["CPUExecutionProvider"])
        self.fe = WhisperFeatureExtractor(chunk_length=ST_WINDOW_S)

        if sensevoice_dir is None:
            model = hf_hub_download(SENSEVOICE_REPO, "model.int8.onnx")
            tokens = hf_hub_download(SENSEVOICE_REPO, "tokens.txt")
        else:
            model = os.path.join(sensevoice_dir, "model.int8.onnx")
            tokens = os.path.join(sensevoice_dir, "tokens.txt")
        self.asr = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=model, tokens=tokens, num_threads=threads, use_itn=True, language="ko", provider="cpu")

        self.alpha, self.scale, self.beta, self.cap = alpha, scale, beta, cap
        self._silence_key: float | None = None
        self._level = 0.0
        self._debug = open(debug_log, "a", encoding="utf-8") if debug_log else None

    # ------------------------------------------------------------------ parts
    def reset(self) -> None:
        self._silence_key = None
        self._level = 0.0

    def _audio_prob(self, audio: np.ndarray) -> float:
        n = ST_WINDOW_S * SAMPLE_RATE
        x = np.asarray(audio, dtype=np.float32)[-n:]
        if len(x) < n:
            x = np.pad(x, (n - len(x), 0))
        feats = self.fe(x, sampling_rate=SAMPLE_RATE, return_tensors="np", padding="max_length",
                        max_length=n, truncation=True, do_normalize=True).input_features
        out = self.st_session.run(None, {"input_features": feats.astype(np.float32)})
        return float(np.asarray(out[0]).reshape(-1)[0])

    def _transcribe(self, speech: np.ndarray) -> str:
        if len(speech) < SAMPLE_RATE // 10:
            return ""
        stream = self.asr.create_stream()
        stream.accept_waveform(SAMPLE_RATE, np.ascontiguousarray(speech, dtype=np.float32))
        self.asr.decode_stream(stream)
        return stream.result.text

    def _text_level(self, audio: np.ndarray, t: float, silence_dur: float) -> float:
        """Ending class of the speech before this silence; computed once per silence."""
        key = round(t - silence_dur, 2)
        if key != self._silence_key:
            cut = len(audio) - int(round(silence_dur * SAMPLE_RATE))      # drop the silence heard so far
            speech = np.asarray(audio[: max(cut, 0)], dtype=np.float32)[-ASR_WINDOW_S * SAMPLE_RATE:]
            text = self._transcribe(speech)
            cls = ko_endings.classify(text)
            self._silence_key, self._level = key, LEVELS[cls]
            if self._debug:
                self._debug.write(f"{t:.2f}\t{cls}\t{text}\n")
                self._debug.flush()
        return self._level

    # ---------------------------------------------------------------- predict
    def predict(self, audio: np.ndarray, t: float, silence_dur: float) -> float:
        level = self._text_level(audio, t, silence_dur)
        p_audio = min(0.99, max(0.01, self._audio_prob(audio)))
        z = (self.alpha * float(np.log(p_audio / (1.0 - p_audio)))
             + self.scale * level
             + self.beta * min(max(silence_dur, 0.0), self.cap))
        return float(1.0 / (1.0 + np.exp(-(z - Z0) / TAU)))
