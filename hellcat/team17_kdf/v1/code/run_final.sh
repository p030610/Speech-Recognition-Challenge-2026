#!/usr/bin/env bash
# Hellcat / KDF: final models on all non-BigVGAN generators, then ONE scoring pass over Eval.
# Model choice (XLS-R + WavLM-large ensemble), steps and learning rate were fixed from the dev experiments in run_dev.sh.
set -u
export KDF_ROOT=${KDF_ROOT:-/workspace/kdf}
cd "$KDF_ROOT"
echo "### STAGE xlsr_all"
python -u code/train_det.py --tag xlsr_all --steps 2000
echo "### STAGE wavlm_all"
python -u code/train_det.py --tag wavlm_all --model microsoft/wavlm-large --steps 2000
echo "### STAGE eval scoring (single pass)"
python -u code/score_det.py --tags xlsr_all wavlm_all --split eval --out "$KDF_ROOT/scores_hellcat.csv"
echo "### STAGE organizers' evaluate.py"
cd kdf-challenge && python evaluation/evaluate.py --protocol "$KDF_ROOT/data/protocol.csv" --scores "$KDF_ROOT/scores_hellcat.csv" --name "Hellcat" --out "$KDF_ROOT/score_hellcat.json"
echo "### ALL DONE"
