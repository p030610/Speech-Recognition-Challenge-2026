@echo off
rem Hellcat / Myanmar: translation candidates on validation (ASR = Seamless + LoRA epoch 3), then MBR selection.
set HF_HOME=hellcat_data/hf
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONIOENCODING=utf-8
cd /d .
python -W ignore mbr.py cands --split val --asr hellcat_data\t_mm\runs\sm_lora1\val_asr_ep3.json
python -W ignore mbr.py select --split val
echo ===== MBR VAL DONE
