@echo off
title Hellcat T6 (Tactical Whisper) training progress
set HF_HOME=hellcat_data/t06_tw/hf
set HF_HUB_OFFLINE=1
set HF_DATASETS_OFFLINE=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONIOENCODING=utf-8
cd /d .
echo Hellcat T6: whisper-small LoRA, LibriSpeech train.100 only, 8 epochs. Log: hellcat_data\t06_tw\runs\t100b\train.log
venv\Scripts\python.exe -u -W ignore tw_train.py --tag t100b --lr 1e-4 --splits clean:train.100 --epochs 8 --eval_every 2000 2> logs\t100b.err
echo.
echo ===== training process ended =====
pause
