#!/usr/bin/env bash
# Hellcat / KDF round 2 (dev only): more generators and longer training, checked on the hard held-out case
# from round 1 (DAC and Mimi unseen: 16.6 % mean dev EER at 2000 steps). Eval files are not read here.
set -u
export KDF_ROOT=${KDF_ROOT:-/workspace/kdf}
cd "$KDF_ROOT"
echo "### STAGE gen (round-2 generators)"
python -u code/make_fakes_ext.py --gens univnet snac encodec_3 encodec_12 vocos_enc12 --splits train dev
echo "### STAGE X1 xlsr_logo_codec_long  (DAC and Mimi held out, 6000 steps, 13 training generators)"
python -u code/train_det.py --tag xlsr_logo_codec_long --holdout dac_16 dac_24 dac_44 mimi --steps 6000 --eval_every 2000
echo "### STAGE X2 wavlm_logo_codec_long  (same, WavLM-large)"
python -u code/train_det.py --tag wavlm_logo_codec_long --model microsoft/wavlm-large --holdout dac_16 dac_24 dac_44 mimi --steps 6000 --eval_every 2000
echo "### STAGE X3 ensemble of X1 and X2 on dev"
python -u code/score_det.py --tags xlsr_logo_codec_long wavlm_logo_codec_long --split dev
echo "### ALL DONE"
