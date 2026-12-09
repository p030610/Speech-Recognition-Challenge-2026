#!/usr/bin/env bash
# Hellcat / KBO-Listen: wait for the dataset, cut chunks, then a small end-to-end pilot (200 train clips, 1 epoch) scored on dev.
set -u
export KBO_ROOT=${KBO_ROOT:-/workspace/kbo}
cd "$KBO_ROOT"
until grep -q "DL_DONE" dl.log; do sleep 15; done
echo "### STAGE dataset"; tail -4 dl.log
echo "### STAGE chunks"
python -u code/kbo_prep.py
echo "### STAGE pilot fine-tune (200 clips, 1 epoch) and dev decoding"
python -u code/kbo_ft.py --tag pilot --train_clips 200 --epochs 1 --bs 4 --grad_acc 4 --max_sec 20 --decode_bs 16 --decode dev
echo "### STAGE dev score"
python -u code/kbo_eval.py runs/pilot/out_dev.json dev
echo "### ALL DONE"
