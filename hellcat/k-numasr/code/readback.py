"""Read the synthetic clips back with the base Qwen3-ASR (used to drop clips whose numbers the TTS mispronounced)."""
import json, os, sys

import torch

T = r"hellcat_data\t_num"


def main():
    from qwen_asr import Qwen3ASRModel
    out_p = os.path.join(T, "syn_readback.json")
    done = json.load(open(out_p, encoding="utf-8")) if os.path.exists(out_p) else {}
    fs = sorted(f[:-4] for f in os.listdir(os.path.join(T, "syn_audio")) if f.endswith(".wav"))
    todo = [f for f in fs if f not in done]
    print("read back %d clips (%d already done)" % (len(todo), len(done)), flush=True)
    m = Qwen3ASRModel.from_pretrained("Qwen/Qwen3-ASR-1.7B", dtype=torch.bfloat16, device_map="cuda:0", max_new_tokens=200)
    bs = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    for i in range(0, len(todo), bs):
        ch = todo[i:i + bs]
        res = m.transcribe(audio=[os.path.join(T, "syn_audio", f + ".wav") for f in ch], language="Korean")
        for f, r in zip(ch, res):
            done[f] = (r.text or "").strip()
        if (i // bs) % 25 == 0:
            json.dump(done, open(out_p, "w", encoding="utf-8"), ensure_ascii=False)
            print("  %d/%d" % (i + len(ch), len(todo)), flush=True)
    json.dump(done, open(out_p, "w", encoding="utf-8"), ensure_ascii=False)
    print("EXIT", len(done))


if __name__ == "__main__":
    main()
