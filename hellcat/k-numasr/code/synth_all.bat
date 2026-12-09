@echo off
rem Hellcat / K-NumASR: speak the 4,200 training sentences with three local TTS systems.
set HF_HOME=hellcat_data/t17v2/hf
set TTS_HOME=hellcat_data/t17v2/tts
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONIOENCODING=utf-8
cd /d .
echo ===== [1/3] MMS-TTS
python -W ignore synth.py mms --text hellcat_data\t_num\syn_text.csv --out hellcat_data\t_num\syn_audio
echo ===== [2/3] XTTS-v2
python -W ignore synth.py xtts --text hellcat_data\t_num\syn_text.csv --out hellcat_data\t_num\syn_audio
echo ===== [3/3] Qwen3-TTS
python -W ignore synth.py qwen --text hellcat_data\t_num\syn_text.csv --out hellcat_data\t_num\syn_audio --batch 8
echo ===== SYNTH ALL DONE

