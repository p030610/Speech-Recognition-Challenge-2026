"""Hellcat / KDF v2: frozen-backbone features (per layer: time mean and time std) for a list of files -> .npz

  python feats.py <backbone> <list.csv with columns utt_id,path> <out.npz>
Backbones: microsoft/wavlm-large, facebook/wav2vec2-xls-r-300m, openai/whisper-large-v3 (encoder), ...
"""
import csv, os, sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from det import load

DEV = os.environ.get("KDF_DEV", "cuda")
DT = torch.float16 if DEV == "cuda" else torch.float32


@torch.no_grad()
def main():
    name, lst, out = sys.argv[1:4]
    rows = list(csv.DictReader(open(lst, encoding="utf-8")))
    whisper = "whisper" in name
    if whisper:
        from transformers import WhisperFeatureExtractor, WhisperModel
        fe = WhisperFeatureExtractor.from_pretrained(name)
        m = WhisperModel.from_pretrained(name, torch_dtype=DT).encoder.to(DEV).eval()
    else:
        from transformers import AutoModel
        m = AutoModel.from_pretrained(name, torch_dtype=DT).to(DEV).eval()
    mu, sd = [], []
    bs = 16
    for i in range(0, len(rows), bs):
        xs = [load(r["path"]) for r in rows[i:i + bs]]
        n = min(len(x) for x in xs)
        if whisper:
            f = fe([x[:n] for x in xs], sampling_rate=16000, return_tensors="pt").input_features.to(DEV).to(DT)
            hs = torch.stack(m(f, output_hidden_states=True).hidden_states)[:, :, : n // 320]   # L,B,T,H (drop the padded part)
        else:
            x = torch.from_numpy(np.stack([x[:n] for x in xs])).to(DEV)
            x = ((x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-7)).to(DT)
            hs = torch.stack(m(x, output_hidden_states=True).hidden_states)
        hs = hs.float()
        mu.append(hs.mean(2).permute(1, 0, 2).cpu().numpy().astype(np.float16))    # B,L,H
        sd.append(hs.std(2).permute(1, 0, 2).cpu().numpy().astype(np.float16))
        if (i // bs) % 50 == 0:
            print("  %d/%d" % (i, len(rows)), flush=True)
    np.savez(out, utt_id=np.array([r["utt_id"] for r in rows]), mu=np.concatenate(mu), sd=np.concatenate(sd))
    print("EXIT", out, np.concatenate(mu).shape)


if __name__ == "__main__":
    main()
