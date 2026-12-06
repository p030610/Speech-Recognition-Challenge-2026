"""Hellcat / TYE: SenseVoiceSmall CTC log-likelihood of every candidate text (ROVER transcript and its single-edit
alternatives) given the utterance audio, at playback speeds 0.9 / 1.0 / 1.1.  Audio-only acoustic evidence from a model
that is independent of our Whisper / Qwen systems.  Nothing here reads references.

  python sv_ctc_score.py rescore_feats_sv0.5.json rescore_feats_sv1.0.json
Adds scores["sv_ctc"] = {"id\\ttext": [sum over speeds of log P(text|audio), number of tokens]} to each file (in place).
"""
import json, os, sys, time

import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("HC_OUT", os.path.join(os.environ.get("HC_ROOT", os.path.dirname(HERE)), "out"))
DATA = os.environ.get("HC_DATA", os.path.join(os.environ.get("HC_ROOT", os.path.dirname(HERE)), "data"))
SPEEDS = [0.9, 1.0, 1.1]


def resample(x, sr, speed):
    from math import gcd
    from scipy.signal import resample_poly
    tgt = int(round(16000 / speed))
    g = gcd(sr, tgt)
    return resample_poly(x, tgt // g, sr // g).astype(np.float32)


@torch.no_grad()
def ctc_logprobs(model, frontend, wav):
    from funasr.utils.load_utils import extract_fbank
    speech, lens = extract_fbank([torch.from_numpy(wav)], data_type="sound", frontend=frontend)
    speech, lens = speech.cuda(), lens.cuda()
    m = model
    lq = m.embed(torch.LongTensor([[m.lid_dict["ko"]]]).cuda()).repeat(speech.size(0), 1, 1)
    tq = m.embed(torch.LongTensor([[m.textnorm_dict["woitn"]]]).cuda()).repeat(speech.size(0), 1, 1)
    speech = torch.cat((tq, speech), dim=1)
    eq = m.embed(torch.LongTensor([[1, 2]]).cuda()).repeat(speech.size(0), 1, 1)
    speech = torch.cat((torch.cat((lq, eq), dim=1), speech), dim=1)
    lens = lens + 4
    enc, enc_lens = m.encoder(speech, lens)
    if isinstance(enc, tuple):
        enc = enc[0]
    lp = m.ctc.log_softmax(enc)[0, 4:enc_lens[0].item()].float()
    return lp


def main():
    from funasr import AutoModel
    am = AutoModel(model="FunAudioLLM/SenseVoiceSmall", hub="hf", device="cuda:0", disable_update=True)
    model, tok, frontend = am.model.eval(), am.kwargs["tokenizer"], am.kwargs["frontend"]
    blank = model.blank_id
    files = sys.argv[1:]
    feats = {f: json.load(open(os.path.join(OUT, f), encoding="utf-8")) for f in files}
    need = {}  # (split, id) -> set(texts)
    for F in feats.values():
        for s, d in F["data"].items():
            for i, v in d.items():
                need.setdefault((s, i), set()).update([v["base"]] + [a["text"] for a in v["alts"]])
    paths = {}
    for s in ("train", "eval"):
        for it in json.load(open(os.path.join(DATA, s, "inputs.json"), encoding="utf-8"))["items"]:
            paths[(s, it["id"])] = os.path.join(DATA, s, "audio", it["audio"].split("/")[-1])
    out, t0 = {}, time.time()
    for k, ((s, i), texts) in enumerate(sorted(need.items())):
        x, sr = sf.read(paths[(s, i)], dtype="float32", always_2d=False)
        if x.ndim > 1:
            x = x.mean(1)
        texts = sorted(texts)
        ids = [tok.encode(t) for t in texts]
        tot = np.zeros(len(texts))
        for sp in SPEEDS:
            lp = ctc_logprobs(model, frontend, resample(x, sr, sp))
            T = lp.shape[0]
            for j, y in enumerate(ids):
                if not y or len(y) > T:
                    tot[j] += -1e4
                    continue
                l = torch.nn.functional.ctc_loss(lp.unsqueeze(1), torch.tensor([y]).cuda(), torch.tensor([T]).cuda(), torch.tensor([len(y)]).cuda(),
                                                 blank=blank, reduction="sum", zero_infinity=True)
                tot[j] += -l.item()
        for t, v, y in zip(texts, tot, ids):
            out[i + "\t" + t] = [float(v), len(y)]
        if k % 100 == 0:
            print("  %d/%d utterances (%.0f s)" % (k, len(need), time.time() - t0), flush=True)
    for f, F in feats.items():
        F["scores"]["am_sv_ctc"] = out
        json.dump(F, open(os.path.join(OUT, f), "w", encoding="utf-8"), ensure_ascii=False)
        print("updated", f, flush=True)
    print("EXIT", len(out), "%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
