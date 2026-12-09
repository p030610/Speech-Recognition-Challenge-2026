#!/usr/bin/env bash
# Full reproduction of the Hellcat entry (Cascade vs Direct - Korean spoken intent recognition).
# Run from an empty work folder with a GPU:   bash /path/to/t_slu/run_all.sh
#   HOST = clone of the host repo (cloned here if missing), PY = python with torch/transformers/
#   qwen-asr/soundfile/soxr/pyarrow/scikit-learn/jiwer/huggingface_hub.
# One GPU process at a time.  On a shared GPU set SLU_GPU_FRAC (<= 0.25) and SLU_MIN_FREE_GIB.
set -euo pipefail
CODE=$(cd "$(dirname "$0")" && pwd)
HOST=${HOST:-repo}
PY=${PY:-python}
[ -d "$HOST" ] || git clone https://github.com/gitminseung/cascade-vs-direct-slu.git "$HOST"
mkdir -p data out/asr log results ckpt

# 1) splits, exactly as the host's data/prepare_data.py (stops if the eval IDs differ from the host's eval.jsonl)
$PY "$CODE/prep_data.py" --repo "$HOST" --out data

# 2) ASR transcripts of the audio-train split (used for selection only)
for e in turbo qwen; do
  $PY "$CODE/asr.py" --engine $e --manifest data/train_audio/train.jsonl --root data --out out/asr/train_audio.$e.jsonl
done

# 3) text classifiers, trained on MASSIVE ko-KR `train` text only; each also writes its
#    probabilities for the audio-train utterances (out/probs/<tag>.text.npz).
#    The four marked [final] are the ones the selection step picked in our run.
$PY "$CODE/train_clf.py" --model klue/roberta-base  --tag klueB2 --jobs text --seeds 43,44 --save_text --epochs 5 --lr 3e-5   # s44 [final]
$PY "$CODE/train_clf.py" --model klue/roberta-large --tag klueL  --jobs text --seeds 42 --save_text --train_top 8 --epochs 5 --lr 2e-5   # [final]
$PY "$CODE/train_clf.py" --model monologg/koelectra-base-v3-discriminator --tag koelB --jobs text --seeds 42 --save_text --epochs 6 --lr 5e-5   # [final]
$PY "$CODE/train_clf.py" --model klue/bert-base     --tag kbertB --jobs text --seeds 42 --save_text --epochs 5 --lr 3e-5   # [final]
#    Candidate that was tried and not picked: klue/roberta-base that also trains on the audio-train texts
#    (gold + ASR transcripts); judged by speaker-disjoint 5-fold out-of-fold predictions.
$PY "$CODE/train_clf.py" --model klue/roberta-base  --tag klueB  --jobs text,cv,final --epochs 5 --lr 3e-5

# 4) choose which classifiers / transcripts to average, on the audio-train split only -> out/config.json
$PY "$CODE/select_config.py" --sources klueB:cv,klueB2_s43:text,klueB2_s44:text,klueL_s42:text,koelB_s42:text,kbertB_s42:text

# 5) eval inference, batch 1, in stages (ASR engines, then classifiers)
$PY "$CODE/infer_e2e.py" --stage asr --engine turbo --repo "$HOST"
$PY "$CODE/infer_e2e.py" --stage asr --engine qwen  --repo "$HOST"
$PY "$CODE/infer_e2e.py" --stage clf --repo "$HOST" --config out/config.json --ckpt ckpt --name hellcat_cascade

# 6) score with the host's unmodified script (this is the only step that looks at eval labels)
$PY "$HOST/evaluation/evaluate.py" results/preds_hellcat_cascade.jsonl
