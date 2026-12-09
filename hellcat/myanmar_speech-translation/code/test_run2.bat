@echo off
rem Hellcat / Myanmar: final system on the test split (second test scoring; configuration fixed on validation).
set HF_HOME=hellcat_data/hf
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONIOENCODING=utf-8
cd /d .
echo ===== [1/3] ASR: SeamlessM4T v2 + LoRA epoch 3
python -W ignore asr_lora_run.py --split test --lora hellcat_data\t_mm\runs\sm_lora1\lora_ep3 --out hellcat_data\t_mm\test_run2\test_asr.json
echo ===== [2/3] translation candidates
python -W ignore mbr.py cands --split test --asr hellcat_data\t_mm\test_run2\test_asr.json
echo ===== [3/3] MBR selection and scoring
python -W ignore mbr.py select --split test --n 4
echo ===== TEST RUN 2 DONE
