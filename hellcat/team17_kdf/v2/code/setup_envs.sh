set -x
cd /h/hellcat_data/t17v2
export UV_LINK_MODE=copy
uv venv envs/coqui --python 3.11 || exit 1
uv pip install --python envs/coqui/Scripts/python.exe torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || exit 1
uv pip install --python envs/coqui/Scripts/python.exe coqui-tts==0.28.0 transformers==4.57.6 uroman vocos soundfile scipy pyarrow tqdm "huggingface_hub<1.0" || exit 1
uv venv envs/qwen --python 3.11 || exit 1
uv pip install --python envs/qwen/Scripts/python.exe torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128 || exit 1
uv pip install --python envs/qwen/Scripts/python.exe qwen-tts==0.1.1 soundfile scipy tqdm || exit 1
envs/coqui/Scripts/python.exe -c "import torch, TTS, transformers; print('coqui ok', torch.__version__, torch.cuda.is_available(), TTS.__version__, transformers.__version__)"
envs/qwen/Scripts/python.exe -c "import torch, qwen_tts, transformers; print('qwen ok', torch.__version__, torch.cuda.is_available(), transformers.__version__)"
echo EXIT
