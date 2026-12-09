"""Hellcat / KBO-Listen: decoded chunk texts -> action codes -> organizers' state machine -> B-S-O at every query.

The answer at query time t[k] uses the codes of chunks 0..k only (audio up to t[k]).

  python kbo_eval.py runs/full/out_dev.json dev            # prints the organizers' metrics
  python kbo_eval.py runs/full/out_test.json test pred.json  # writes the submission file (no answers available)
"""
import json, os, re, sys

ROOT = os.environ.get("KBO_ROOT", "/workspace/kbo")
sys.path.insert(0, os.path.join(ROOT, "kbo-listen"))
from kbolisten.state_machine import answer_queries
from kbolisten.evaluate import evaluate, load_groups

CODE = re.compile(r"\[(B|S|F|W|P[0-3]|C[0-3][0-2]|O[0-3]|NB)\]")
SIMPLE = {"B": "ball", "S": "strike", "F": "foul", "W": "walk"}


def actions_of(text, t):
    acts = []
    for c in CODE.findall(text):
        if c in SIMPLE:
            acts.append((t, SIMPLE[c], {}))
        elif c[0] == "P":
            acts.append((t, "in_play", {"outs": int(c[1])}))
        elif c[0] == "C":
            acts.append((t, "set_count", {"b": int(c[1]), "s": int(c[2])}))
        elif c[0] == "O":
            acts.append((t, "set_outs", {"o": int(c[1])}))
        else:
            acts.append((t, "new_batter", {}))
    return acts


def predict(out):
    pred = {}
    for cid, chunks in out.items():
        chunks = sorted(chunks, key=lambda c: c["k"])
        acts = [a for c in chunks for a in actions_of(c["text"], c["t"])]
        pred[cid] = answer_queries(acts, [c["t"] for c in chunks])
    return pred


def main():
    out = json.load(open(sys.argv[1], encoding="utf-8"))
    split = sys.argv[2]
    pred = predict(out)
    if len(sys.argv) > 3:
        json.dump(pred, open(sys.argv[3], "w", encoding="utf-8"))
        print("wrote", sys.argv[3], "clips", len(pred), "queries", sum(len(v) for v in pred.values()))
    gt_path = os.path.join(ROOT, "kbo-listen", "dataset", split, "gt.json")
    if os.path.exists(gt_path):
        gt = json.load(open(gt_path, encoding="utf-8"))
        gt = {c: gt[c] for c in pred}
        sc = evaluate(gt, pred, load_groups(os.path.join(ROOT, "kbo-listen", "dataset", split, "meta.jsonl")))
        for k, v in sc.items():
            print("=== %-12s exact %.2f%%  B %.2f  S %.2f  O %.2f  (n=%s) ===" % (k, 100 * v["exact"], 100 * v.get("b", 0), 100 * v.get("s", 0), 100 * v.get("o", 0), v.get("n", "?")))


if __name__ == "__main__":
    main()
