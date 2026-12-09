"""Shared paths and small helpers. No labels are read anywhere in this file."""
import hashlib
import json
import os
from pathlib import Path

# Large files (models, embeddings, outputs) live under T_SPK_DATA, not next to the code.
DATA_ROOT = Path(os.environ.get('T_SPK_DATA', Path(__file__).resolve().parent/'work'))
REPO = Path(os.environ.get('T_SPK_REPO', DATA_ROOT/'repo'))      # clone of coldbay/speaker-invariance-challenge
MODEL_DIR = DATA_ROOT/'models'
EMB_DIR = DATA_ROOT/'embeddings'

PADS = (0., .5, 1., 1.5, 2., 2.5, 3., 3.5, 4.)
CONDITIONS = [f'pad{round(p*1000):04d}ms_fwd' for p in PADS] + ['pad0000ms_rev']

# Public speaker-embedding checkpoints (WeSpeaker project, VoxCeleb2-dev training), pinned by revision.
MODELS = {
    'resnet34':  ('Wespeaker/wespeaker-voxceleb-resnet34-LM', 'f0c48c298fd835726c27956a5d617bad7115627e', 'voxceleb_resnet34_LM.onnx', 'CC-BY-4.0'),
    'resnet152': ('Wespeaker/wespeaker-voxceleb-resnet152-LM', '4adba1525a6c9d5fff74b6df43a6ec97a86c4112', 'voxceleb_resnet152_LM.onnx', 'Apache-2.0'),
    'resnet221': ('Wespeaker/wespeaker-voxceleb-resnet221-LM', '26732f43821f238bfb258c5ef54924a798e62118', 'voxceleb_resnet221_LM.onnx', 'Apache-2.0'),
    'resnet293': ('Wespeaker/wespeaker-voxceleb-resnet293-LM', '6e6bffe5bf3d772a1f143dc6dbfea58a0799ea83', 'voxceleb_resnet293_LM.onnx', 'CC-BY-4.0'),
    'campplus':  ('Wespeaker/wespeaker-voxceleb-campplus-LM', 'c5e01c6fcffcce160861e7e79782828320192b5c', 'voxceleb_CAM++_LM.onnx', 'Apache-2.0'),
    'ecapa1024': ('Wespeaker/wespeaker-voxceleb-ecapa-tdnn1024-LM', '4a2565b246f1d0d00e2201b66a5ff9bc016a3306', 'voxceleb_ECAPA1024_LM.onnx', 'Apache-2.0'),
    'dfresnet114': ('Wespeaker/wespeaker-voxceleb-gemini-DFresnet114-LM', '7363a2fca98df66956636056443c89fe62baccc3', 'voxceleb_gemini_dfresnet114_LM.onnx', 'Apache-2.0'),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]
