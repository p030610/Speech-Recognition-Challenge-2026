@echo off
rem Hellcat / Myanmar: LoRA fine-tuning of NLLB-200 1.3B on the organizers' train translation pairs.
set HF_HOME=hellcat_data/hf
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONIOENCODING=utf-8
cd /d .
python -W ignore nllb_lora.py --model facebook/nllb-200-distilled-1.3B --out hellcat_data\t_mm\runs\nllb_lora2 --epochs 3 --bs 8 --lr 2e-4
echo ===== NLLB TRAIN DONE
