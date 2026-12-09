"""Hellcat / KDF v2: detector model and file scoring (shared by diagnostics, training and submission scoring)."""
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

EDGE = 1600   # 0.1 s dropped at both ends of every file: edges carry the fade


class Det(nn.Module):
    def __init__(self, name):
        super().__init__()
        from transformers import AutoModel
        self.ssl = AutoModel.from_pretrained(name)
        self.ssl.config.apply_spec_augment = False
        n, h = self.ssl.config.num_hidden_layers + 1, self.ssl.config.hidden_size
        self.w = nn.Parameter(torch.zeros(n))
        self.head = nn.Sequential(nn.Linear(2 * h, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 1))

    def embed(self, x):
        x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-7)
        hs = torch.stack(self.ssl(x, output_hidden_states=True).hidden_states)  # L, B, T, H
        h = (self.w.softmax(0)[:, None, None, None] * hs).sum(0)
        return torch.cat([h.mean(1), h.std(1)], -1).float()

    def forward(self, x):
        return self.head(self.embed(x)).squeeze(-1)


def load(path):
    x, sr = sf.read(path, dtype="float32", always_2d=False)
    assert sr == 16000, path
    if x.ndim > 1:
        x = x.mean(1)
    return x[EDGE:-EDGE] if len(x) > 4 * EDGE else x


@torch.no_grad()
def score(model, paths, bs=32, emb=False):
    """Logit (higher = generated) per file; files are grouped by length so no padding is needed."""
    model.eval()
    out = [None] * len(paths)
    xs = [load(p) for p in paths]
    order = sorted(range(len(xs)), key=lambda i: len(xs[i]))
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and j - i < bs and len(xs[order[j]]) == len(xs[order[i]]):
            j += 1
        x = torch.from_numpy(np.stack([xs[k] for k in order[i:j]])).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            y = model.embed(x) if emb else model(x)
        for k, v in zip(order[i:j], y.float().cpu().numpy()):
            out[k] = v
        i = j
    return np.stack(out)
