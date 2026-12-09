#!/usr/bin/env bash
# Reproduce the Hellcat numbers with the organizer's unmodified evaluator (CPU, about 10-20 minutes).
# usage: bash reproduce.sh /path/to/speech_leaderboard
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LB="${1:?path to a clone of gimghoon/speech_leaderboard}"
cd "$LB"
pip install -q -r requirements.txt -r "$HERE/requirements.txt"
[ -d data/ext_ko/audio ] || python tools/fetch_ext_ko.py data/ext_ko
python tools/split_ext_ko.py data/ext_ko

# 1) one causal run over all 377 clips (dev and test are scored from the same file)
python -m evaluator.run --detector "$HERE/detector.py:HellcatEOT" \
    --annotations data/ext_ko/annotations.jsonl --audio-dir data/ext_ko/audio \
    --out scores/hellcat/ext_ko.jsonl

# 2) Ext-dev: the Lat@5% rule found here is the Fixed rule
python -m evaluator.score --annotations data/ext_ko/dev.jsonl --scores scores/hellcat/ext_ko.jsonl \
    --dataset ext_dev --name "Hellcat SmartTurn+KoEnding" --out reports/hellcat__ext_dev.json

# 3) Ext-test with the Fixed rule chosen on Ext-dev (theta, d, T)
python -m evaluator.score --annotations data/ext_ko/test.jsonl --scores scores/hellcat/ext_ko.jsonl \
    --dataset ext_test --name "Hellcat SmartTurn+KoEnding" --fixed 0.39,0.2,2.0 \
    --compare scores/k1/ext_ko.jsonl --out reports/hellcat__ext_test.json
