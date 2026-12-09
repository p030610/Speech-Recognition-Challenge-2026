#!/usr/bin/env bash
# Hellcat / KDF: data generation and dev-only experiments. Eval files are not read by anything here.
set -u
export KDF_ROOT=${KDF_ROOT:-/workspace/kdf}
cd "$KDF_ROOT"
HIFI="hifigan_t5 sb_hifigan_16 sb_hifigan_22 sb_hifigan_lj"
echo "### STAGE gen"
python -u code/make_fakes_ext.py --gens all --splits train dev
echo "### STAGE A xlsr_vocos_only  (organizers' train data only; every other generator is unseen)"
python -u code/train_det.py --tag xlsr_vocos_only --only vocos --steps 1500
echo "### STAGE B xlsr_logo_hifigan  (HiFi-GAN family held out)"
python -u code/train_det.py --tag xlsr_logo_hifigan --holdout $HIFI --steps 2000
echo "### STAGE C xlsr_logo_codec  (DAC and Mimi held out)"
python -u code/train_det.py --tag xlsr_logo_codec --holdout dac_16 dac_24 dac_44 mimi --steps 2000
echo "### STAGE D wavlm_logo_hifigan  (WavLM-large, HiFi-GAN family held out)"
python -u code/train_det.py --tag wavlm_logo_hifigan --model microsoft/wavlm-large --holdout $HIFI --steps 2000
echo "### ALL DONE"
