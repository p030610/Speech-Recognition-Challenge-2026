"""Speaker-embedding extraction with a cache keyed by the audio bytes (CPU only, no labels).

Frontend follows the organizer's WeSpeaker baseline (run_wespeaker.py): 80-bin Kaldi fbank,
25/10 ms, hamming, dither 0, utterance mean normalisation, PCM16 units.
Because the cache key is the SHA1 of the cropped PCM bytes, the same crop found in another
input condition (shifted by leading silence, or with enrollment order reversed) is not recomputed.
"""
import hashlib
import os
import pickle

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort

from common import EMB_DIR, MODEL_DIR

RATE = 16000
MIN_SAMPLES = int(.3*RATE)   # shorter crops are repeated up to this length so every segment gets a prediction


def fbank(samples):
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = RATE
    opts.frame_opts.frame_length_ms = 25
    opts.frame_opts.frame_shift_ms = 10
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = True
    opts.frame_opts.window_type = 'hamming'
    opts.mel_opts.num_bins = 80
    opts.mel_opts.low_freq = 20
    opts.mel_opts.high_freq = 0
    opts.use_energy = False
    bank = knf.OnlineFbank(opts)
    bank.accept_waveform(RATE, samples.tolist())
    bank.input_finished()
    values = np.stack([bank.get_frame(i) for i in range(bank.num_frames_ready)])
    return (values - values.mean(axis=0, keepdims=True)).astype(np.float32)


def tile(pcm, minimum):
    if len(pcm) == 0:
        raise ValueError('empty crop')
    if len(pcm) >= minimum:
        return pcm
    return np.tile(pcm, int(np.ceil(minimum/len(pcm))))[:max(minimum, len(pcm))]


class Embedder:
    def __init__(self, names, threads=8):
        self.names = list(names)
        self.threads = threads
        self.sessions, self.cache, self.dirty, self.features = {}, {}, set(), {}
        EMB_DIR.mkdir(parents=True, exist_ok=True)
        for name in self.names:
            path = EMB_DIR/f'{name}.pkl'
            self.cache[name] = pickle.loads(path.read_bytes()) if path.exists() else {}

    def session(self, name):
        if name not in self.sessions:
            options = ort.SessionOptions()
            options.intra_op_num_threads = self.threads
            options.inter_op_num_threads = 1
            self.sessions[name] = ort.InferenceSession(str(MODEL_DIR/f'{name}.onnx'), options, providers=['CPUExecutionProvider'])
        return self.sessions[name]

    def embed(self, name, pcm, min_seconds=.3):
        """pcm: int16 array. Returns a unit-length embedding."""
        pcm = tile(np.ascontiguousarray(pcm, dtype='<i2'), max(MIN_SAMPLES, int(min_seconds*RATE)))
        key = hashlib.sha1(pcm.tobytes()).hexdigest()
        store = self.cache[name]
        if key not in store:
            if key not in self.features:
                if len(self.features) > 64:
                    self.features.clear()
                self.features[key] = fbank(pcm.astype(np.float32))
            session = self.session(name)
            vector = session.run([session.get_outputs()[0].name], {session.get_inputs()[0].name: self.features[key][None]})[0].reshape(-1)
            norm = float(np.linalg.norm(vector))
            if not np.isfinite(norm) or norm <= 1e-12:
                raise ValueError('Non-finite or zero speaker embedding')
            store[key] = (vector/norm).astype(np.float32)
            self.dirty.add(name)
        return store[key]

    def save(self):
        for name in sorted(self.dirty):
            path = EMB_DIR/f'{name}.pkl'
            tmp = path.with_suffix('.tmp')
            tmp.write_bytes(pickle.dumps(self.cache[name], protocol=4))
            tmp.replace(path)
        self.dirty.clear()
