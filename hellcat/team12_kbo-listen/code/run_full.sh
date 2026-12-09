#!/usr/bin/env bash
# Hellcat / KBO-Listen: full fine-tuning on all 2000 train clips, then dev and test decoding and the dev score.
set -u
export KBO_ROOT=${KBO_ROOT:-/workspace/kbo}
cd "$KBO_ROOT"
echo "### STAGE full fine-tune (2000 clips, 2 epochs)"
python -u code/kbo_ft.py --tag full --epochs 2 --lr 2e-5 --bs 4 --grad_acc 4 --max_sec 20 --decode_bs 16 --decode dev test
echo "### STAGE dev score"
python -u code/kbo_eval.py runs/full/out_dev.json dev
echo "### STAGE test prediction file"
python -u code/kbo_eval.py runs/full/out_test.json test runs/full/pred_test.json
echo "### ALL DONE"
