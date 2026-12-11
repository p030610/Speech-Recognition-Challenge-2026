"""Hellcat SmartTurn+KoEnding as an eot-bench pointwise adapter (Korean).

For every grid point the harness passes the causal audio up to that time and the causal message history (the
user's words visible after the transcript lag). The score adds three cues, as in the Hellcat detector submitted to
the Korean EoT leaderboard (fusion numbers unchanged, chosen on the old Ext-dev half before v4):

  1. audio   Smart Turn v3.2 probability on the last 8 s.
  2. text    ending class of the user's speech before the pause (`ko_endings.classify`): the higher of
             (a) SenseVoice-Small's transcript of the last 12 s of speech before the pause and
             (b) the visible user words in the harness messages (when they are not "unfinished").
  3. silence how long the pause has lasted, measured here on the audio with Silero VAD (the harness does not pass
             it to pointwise adapters); the gain stops growing after 1.5 s.

    z = 0.5*logit(p_audio) + 2.0*level + 4.0*min(silence_s, 1.5),   p = sigmoid((z - 4) / 4)

No `score_point`: the harness scores the whole span (first threshold crossing for the policy metrics).
Only past audio is used. Models: Smart Turn v3.2 (BSD-2), SenseVoice-Small ONNX int8 (FunASR model license),
Silero VAD ONNX (MIT). Nothing was trained.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

import ko_endings

SR = 16000
ST_WINDOW_S = 8
ASR_WINDOW_S = 12
VAD_WINDOW_S = 2.0
VAD_FRAME = 512
VAD_SPEECH = 0.5
LEVELS = {"final_formal": 2.0, "final_q": 2.0, "final_stmt": 1.0, "weak_polite": -1.0,
          "cont_polite": -2.0, "nonfinal": -2.0, "empty": -2.0}
ALPHA, SCALE, BETA, CAP = 0.5, 2.0, 4.0, 1.5
Z0, TAU = 4.0, 4.0


class HellcatKoEotAdapter:
    display_name = "Hellcat SmartTurn+KoEnding"
    adapter_id = "hellcat-smartturn-koending-v4"

    def __init__(self, threads: int = 4) -> None:
        import onnxruntime as ort
        import sherpa_onnx
        from huggingface_hub import hf_hub_download
        from transformers import WhisperFeatureExtractor

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.st = ort.InferenceSession(hf_hub_download("pipecat-ai/smart-turn-v3", "smart-turn-v3.2-gpu.onnx"),
                                       sess_options=so, providers=["CPUExecutionProvider"])
        self.fe = WhisperFeatureExtractor(chunk_length=ST_WINDOW_S)
        vo = ort.SessionOptions()
        vo.intra_op_num_threads = 1
        vo.inter_op_num_threads = 1
        self.vad = ort.InferenceSession(hf_hub_download("onnx-community/silero-vad", "onnx/model.onnx"),
                                        sess_options=vo, providers=["CPUExecutionProvider"])
        rep = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
        self.asr = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=hf_hub_download(rep, "model.int8.onnx"), tokens=hf_hub_download(rep, "tokens.txt"),
            num_threads=threads, use_itn=True, language="ko", provider="cpu")
        self._asr_cache: dict[str, str] = {}

    def supports_language(self, lang_code: str) -> bool:
        return lang_code == "ko"

    # ------------------------------------------------------------------ cues
    def _trailing_silence(self, x: np.ndarray) -> float:
        """Seconds of non-speech at the end of x (Silero VAD over the last 2 s)."""
        tail = x[-int(VAD_WINDOW_S * SR):]
        n = len(tail) // VAD_FRAME
        if n == 0:
            return 0.0
        tail = tail[len(tail) - n * VAD_FRAME:]
        state = np.zeros((2, 1, 128), dtype=np.float32)
        sr = np.array(SR, dtype=np.int64)
        probs = []
        for i in range(n):
            out, state = self.vad.run(None, {"input": tail[i * VAD_FRAME:(i + 1) * VAD_FRAME][None, :].astype(np.float32),
                                             "state": state, "sr": sr})
            probs.append(float(np.asarray(out).reshape(-1)[0]))
        k = 0
        for p in reversed(probs):
            if p >= VAD_SPEECH:
                break
            k += 1
        return k * VAD_FRAME / SR

    def _transcribe(self, speech: np.ndarray) -> str:
        if len(speech) < SR // 10:
            return ""
        key = hashlib.sha1(np.round(speech[-SR:], 4).tobytes()).hexdigest() + str(len(speech) // 1600)
        if key not in self._asr_cache:
            st = self.asr.create_stream()
            st.accept_waveform(SR, np.ascontiguousarray(speech, dtype=np.float32))
            self.asr.decode_stream(st)
            self._asr_cache[key] = st.result.text
        return self._asr_cache[key]

    @staticmethod
    def _visible_user_text(messages) -> str:
        if messages and messages[-1].get("role") == "user":
            return str(messages[-1].get("content") or "")
        return ""

    # --------------------------------------------------------------- predict
    def predict_batch(self, batch):
        xs, sils, levels = [], [], []
        for item in batch:
            audio = item.get("audio") or {}
            x = np.asarray(audio["array"], dtype=np.float32)
            sr = int(audio["sampling_rate"])
            if sr != SR:
                import librosa
                x = librosa.resample(x, orig_sr=sr, target_sr=SR).astype(np.float32)
            sil = self._trailing_silence(x)
            cut = len(x) - int(round(sil * SR))
            lv_asr = LEVELS[ko_endings.classify(self._transcribe(x[:max(cut, 0)][-ASR_WINDOW_S * SR:]))]
            lv_msg = LEVELS[ko_endings.classify(self._visible_user_text(item.get("messages")))]
            levels.append(max(lv_asr, lv_msg) if lv_msg > -2 else lv_asr)
            sils.append(sil)
            n = ST_WINDOW_S * SR
            w = x[-n:]
            if len(w) < n:
                w = np.pad(w, (n - len(w), 0))
            xs.append(self.fe(w, sampling_rate=SR, return_tensors="np", padding="max_length", max_length=n,
                              truncation=True, do_normalize=True).input_features[0])
        p_audio = self.st.run(None, {"input_features": np.stack(xs).astype(np.float32)})[0].reshape(-1)
        out = []
        for pa, lv, sil in zip(p_audio, levels, sils):
            pa = min(0.99, max(0.01, float(pa)))
            z = ALPHA * math.log(pa / (1 - pa)) + SCALE * lv + BETA * min(max(sil, 0.0), CAP)
            out.append(float(1.0 / (1.0 + math.exp(-(z - Z0) / TAU))))
        return out
