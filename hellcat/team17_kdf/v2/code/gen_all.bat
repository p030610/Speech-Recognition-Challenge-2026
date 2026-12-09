@echo off
rem Hellcat / KDF v2: rebuild the organizers' train and dev generated speech with their own scripts (v2/data).
set HF_HOME=hellcat_data/t17v2/hf
set TTS_HOME=hellcat_data/t17v2/tts
set COQUI_TOS_AGREED=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONIOENCODING=utf-8
set KDF_V1_ROOT=hellcat_data/t17v2/v1root
cd /d hellcat_data\t17v2\work
set PY=..\envs\coqui\Scripts\python.exe
echo ===== [1/7] MMS-TTS train dev
%PY% -W ignore data\make_gen_mms.py --data_dir kdf_data --splits train dev
echo ===== [2/7] kNN-VC, OpenVoice v2: dev (gen + self)
%PY% -W ignore data\make_gen.py --data_dir kdf_data --systems knnvc openvoice_v2 --splits dev --modes gen self
echo ===== [3/7] kNN-VC, OpenVoice v2: eval (self only, human decoder-matched cells)
%PY% -W ignore data\make_gen.py --data_dir kdf_data --systems knnvc openvoice_v2 --splits eval --modes self
echo ===== [4/7] XTTS-v2 dev
%PY% -W ignore data\make_gen.py --data_dir kdf_data --systems xtts_v2 --splits dev --modes gen
echo ===== [5/7] Qwen3-TTS dev
..\envs\qwen\Scripts\python.exe -W ignore data\make_gen_qwen.py --data_dir kdf_data --splits dev --batch 8
echo ===== [6/7] kNN-VC, OpenVoice v2, XTTS-v2: train
%PY% -W ignore data\make_gen.py --data_dir kdf_data --systems knnvc openvoice_v2 xtts_v2 --splits train --modes gen
echo ===== [7/7] Qwen3-TTS train
..\envs\qwen\Scripts\python.exe -W ignore data\make_gen_qwen.py --data_dir kdf_data --splits train --batch 8
echo ===== GEN ALL DONE
