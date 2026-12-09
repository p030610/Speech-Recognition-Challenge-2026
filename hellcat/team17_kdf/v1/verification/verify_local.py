"""Independent re-check of the Hellcat v3 KDF result on a different machine.

1. Every Eval wav is copied to a random file name in one flat folder (no generator folder, no utt_id in the name).
2. The two v3 detectors score the anonymised files; only the audio is read. Standardisation uses DEV bona fide files.
3. Only afterwards are the scores joined back to utt_ids and passed to the organizers' evaluate.py.
If the published number depended on file names, folders or file order, it would not survive this.
"""
import csv, glob, os, random, shutil, sys, secrets
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

KDF = os.environ.get("KDF_DATA", "kdf")          # extracted kdf_eval_v1.zip
OUT = os.environ.get("KDF_VERIFY", "verify")
MODELS = [("microsoft/wavlm-large", os.path.join(os.environ.get("KDF_MODELS", "models"), "wavlm_v3.pt")),
          ("facebook/wav2vec2-xls-r-300m", os.path.join(os.environ.get("KDF_MODELS", "models"), "xlsr_v3.pt"))]
EDGE = 1600


class Det(nn.Module):  # same definition as code/train_det.py
    def __init__(self, name):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        self.ssl = AutoModel.from_config(AutoConfig.from_pretrained(name))   # weights come from the checkpoint below
        self.ssl.config.apply_spec_augment = False
        n, h = self.ssl.config.num_hidden_layers + 1, self.ssl.config.hidden_size
        self.w = nn.Parameter(torch.zeros(n))
        self.head = nn.Sequential(nn.Linear(2 * h, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 1))

    def forward(self, x):
        x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-7)
        hs = torch.stack(self.ssl(x, output_hidden_states=True).hidden_states)
        h = (self.w.softmax(0)[:, None, None, None] * hs).sum(0)
        return self.head(torch.cat([h.mean(1), h.std(1)], -1).float()).squeeze(-1)


def load(p):
    x, sr = sf.read(p, dtype="float32")
    assert sr == 16000 and x.ndim == 1
    return x[EDGE:-EDGE] if len(x) > 4 * EDGE else x


@torch.no_grad()
def score(model, paths):
    out = []
    for p in paths:
        x = torch.from_numpy(load(p))[None].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(float(model(x)))
    return np.array(out)


def main():
    anon = os.path.join(OUT, "anon")
    mapping = os.path.join(OUT, "mapping_DO_NOT_USE_FOR_SCORING.csv")
    if not os.path.exists(mapping):
        rows = [r for r in csv.DictReader(open(os.path.join(KDF, "protocol.csv"), encoding="utf-8")) if r["split"] == "eval"]
        random.Random(secrets.randbits(64)).shuffle(rows)
        os.makedirs(anon, exist_ok=True)
        with open(mapping, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["anon", "utt_id"])
            for r in rows:
                name = secrets.token_hex(8) + ".wav"
                shutil.copyfile(os.path.join(KDF, r["path"]), os.path.join(anon, name))
                w.writerow([name, r["utt_id"]])
    files = sorted(os.listdir(anon))                      # random hex names: the order carries no information
    dev_real = sorted(glob.glob(os.path.join(KDF, "proc", "real", "dev", "*.wav")))
    print("anonymised eval files:", len(files), "| example names:", files[:3], "| dev real:", len(dev_real), flush=True)

    z = np.zeros(len(files))
    for name, ck in MODELS:
        m = Det(name)
        missing = m.load_state_dict(torch.load(ck, map_location="cpu"), strict=True)
        m = m.cuda().eval()
        sr = score(m, dev_real)
        z += (score(m, [os.path.join(anon, f) for f in files]) - sr.mean()) / (sr.std() + 1e-9) / len(MODELS)
        print("scored with", name, "| dev real mean %.3f std %.3f" % (sr.mean(), sr.std()), flush=True)
        del m
        torch.cuda.empty_cache()
    with open(os.path.join(OUT, "anon_scores.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["anon", "score"])
        w.writerows(zip(files, ["%.6f" % v for v in z]))

    # ---- only now: join with the mapping and write the organizers' format
    mp = {r["anon"]: r["utt_id"] for r in csv.DictReader(open(mapping, encoding="utf-8"))}
    with open(os.path.join(OUT, "scores_recheck.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["utt_id", "score"])
        for a, v in zip(files, z):
            w.writerow([mp[a], "%.6f" % v])
    print("wrote", os.path.join(OUT, "scores_recheck.csv"))


if __name__ == "__main__":
    main()
