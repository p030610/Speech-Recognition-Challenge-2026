#!/usr/bin/env bash
# Hellcat / KDF round 3 (dev only): paired crops and partial-residual fakes, on the same held-out case as round 2
# (reference: wavlm_logo_codec_long at step 4000 = held-out mean 10.00 %, dac_24 29.50 %). Eval files are not read here.
set -u
export KDF_ROOT=${KDF_ROOT:-/workspace/kdf}
cd "$KDF_ROOT"
echo "### STAGE Y1 wavlm_logo_codec_pm  (DAC and Mimi held out, paired + partial-residual fakes, 4000 steps)"
python -u code/train_det.py --tag wavlm_logo_codec_pm --model microsoft/wavlm-large --holdout dac_16 dac_24 dac_44 mimi --steps 4000 --eval_every 2000 --paired --mix
echo "### STAGE Y2 wavlm_logo_hifigan_pm  (HiFi-GAN family held out, same training, 4000 steps)"
python -u code/train_det.py --tag wavlm_logo_hifigan_pm --model microsoft/wavlm-large --holdout hifigan_t5 sb_hifigan_16 sb_hifigan_22 sb_hifigan_lj univnet --steps 4000 --eval_every 2000 --paired --mix
echo "### ALL DONE"
