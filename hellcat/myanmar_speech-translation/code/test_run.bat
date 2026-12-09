@echo off
rem Hellcat / Myanmar: final system on the test split (run once).
set HF_HOME=hellcat_data/hf
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONIOENCODING=utf-8
cd /d .
python -W ignore mm_test.py --lora hellcat_data\t_mm\runs\nllb_lora2\lora_ep2
echo ===== TEST RUN DONE
