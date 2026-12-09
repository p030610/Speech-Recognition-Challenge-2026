@echo off
rem Hellcat / K-NumASR: LoRA fine-tuning of Qwen3-ASR-1.7B (synthetic numeric speech + FLEURS ko train).
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set PYTHONIOENCODING=utf-8
cd /d .
python -W ignore train_lora.py --train hellcat_data\t_num\train.jsonl --out hellcat_data\t_num\runs\v2 --epochs 3 --bs 4 --grad_acc 4 --lr 2e-4 --max_sec 16 --ckpt_grad 1
echo ===== TRAIN DONE

