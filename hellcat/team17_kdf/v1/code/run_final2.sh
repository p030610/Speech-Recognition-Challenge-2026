#!/usr/bin/env bash
# Hellcat / KDF: final self-supervised detectors, version 2 (settings fixed from dev rounds 2 and 3):
# all 18 non-BigVGAN generators, 6000 steps, paired crops and partial-residual fakes. No Eval file is read here.
set -u
export KDF_ROOT=${KDF_ROOT:-/workspace/kdf}
cd "$KDF_ROOT"
echo "### STAGE wavlm_all2"
python -u code/train_det.py --tag wavlm_all2 --model microsoft/wavlm-large --steps 6000 --eval_every 3000 --paired --mix
echo "### STAGE xlsr_all2"
python -u code/train_det.py --tag xlsr_all2 --steps 6000 --eval_every 3000 --paired --mix
echo "### ALL DONE"
