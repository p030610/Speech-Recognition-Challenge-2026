#!/usr/bin/env bash
# Hellcat / KDF round 4 (dev only): does more varied bona fide speech stop the detector from flagging unfamiliar real
# recordings? Check set: FLEURS ko_kr validation+test (never trained on in this round). Eval files are not read here.
set -u
export KDF_ROOT=${KDF_ROOT:-/workspace/kdf}
cd "$KDF_ROOT"
echo "### STAGE prep extra real speech (zx, libri)"
python -u code/prep_xreal.py zx libri 2>&1 | grep -E "^===|Error|Traceback|zeroth train"
echo "### STAGE copies of the check set (all generators)"
python -u code/make_fakes_ext.py --gens all --xsets ood_ko 2>&1 | grep -E "^===|Error|Traceback"
echo "### STAGE copies of the extra training speech (6 generators per file)"
python -u code/make_fakes_ext.py --gens all --xsets zx libri --per_file 6 2>&1 | grep -E "^===|Error|Traceback"
echo "### STAGE W0 wavlm_ref  (KDF train only, paired+mix, 4000 steps) - reference for the check set"
python -u code/train_det.py --tag wavlm_ref --model microsoft/wavlm-large --steps 4000 --eval_every 2000 --paired --mix --ood ood_ko
echo "### STAGE W1 wavlm_x1  (+ zx + libri)"
python -u code/train_det.py --tag wavlm_x1 --model microsoft/wavlm-large --steps 4000 --eval_every 2000 --paired --mix --xsets zx libri --ood ood_ko
echo "### STAGE W2 wavlm_x1_aug  (+ zx + libri + channel augmentation)"
python -u code/train_det.py --tag wavlm_x1_aug --model microsoft/wavlm-large --steps 4000 --eval_every 2000 --paired --mix --aug --xsets zx libri --ood ood_ko
echo "### ALL DONE"
