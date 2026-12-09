@echo off
rem Hellcat / KDF v2: Qwen3-TTS train generation only (smaller batch so the GPU can be shared).
set HF_HOME=hellcat_data/t17v2/hf
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONIOENCODING=utf-8
cd /d hellcat_data\t17v2\work
echo ===== [7/7] Qwen3-TTS train (batch 4)
..\envs\qwen\Scripts\python.exe -W ignore data\make_gen_qwen.py --data_dir kdf_data --splits train --batch 4
echo ===== GEN ALL DONE
