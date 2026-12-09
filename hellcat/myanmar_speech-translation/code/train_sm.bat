@echo off
rem Hellcat / Myanmar: LoRA fine-tuning of SeamlessM4T v2 for Myanmar ASR on the organizers' train split.
set HF_HOME=hellcat_data/hf
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONIOENCODING=utf-8
cd /d .
python -W ignore ft_seamless.py --out hellcat_data\t_mm\runs\sm_lora1 --epochs 3 --bs 4 --grad_acc 4 --lr 2e-4
echo ===== SEAMLESS TRAIN DONE
