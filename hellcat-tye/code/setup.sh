#!/usr/bin/env bash
# Hellcat / Trust Your Ears: one-time setup on a rented GPU box (vast.ai, PyTorch image).
set -euo pipefail
ROOT=${HC_ROOT:-/workspace/hc}
mkdir -p "$ROOT/data" "$ROOT/code"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch before:', torch.__version__)"
python -m pip install -q qwen-asr==0.0.6 peft soundfile "datasets==3.6.0" "huggingface-hub>=0.34,<1.0" "pyarrow>=15,<20"
[ -d "$ROOT/TURST-YOUR-EARS" ] || git clone -q --depth 1 https://github.com/jhparktime/TURST-YOUR-EARS "$ROOT/TURST-YOUR-EARS"
if [ ! -f "$ROOT/data/eval/inputs.json" ]; then
  curl -sL -o "$ROOT/data/p.zip" https://github.com/jhparktime/TURST-YOUR-EARS/releases/download/dataset-ko-asr-v2/tye-ko-asr-v2-participant.zip
  echo "444b056c94fe36a9ab0e63a2857560f2477f5bac20a73c50932c2a8ab42a14c9  $ROOT/data/p.zip" | sha256sum -c -
  python -m zipfile -e "$ROOT/data/p.zip" "$ROOT/data"
fi
# The GPU must still work after pip changed packages (an RTX 5090 needs a recent CUDA build of torch).
python - <<'EOF'
import torch, transformers
x = torch.randn(64, 64, device="cuda")
with torch.autocast("cuda", dtype=torch.bfloat16):
    y = (x @ x).float().sum().item()
print("torch", torch.__version__, "| transformers", transformers.__version__, "|", torch.cuda.get_device_name(0),
      "| %.1f GB" % (torch.cuda.get_device_properties(0).total_memory / 2**30))
EOF
ls "$ROOT/data/train" "$ROOT/data/eval" | head -8
echo "=== SETUP OK ==="
