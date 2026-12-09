#!/usr/bin/env bash
# Hellcat / KDF version 2: second (and last) scoring pass over Eval. Everything here was fixed on dev beforehand:
# SSL ensemble = xlsr_all2 + wavlm_all2, spectral branch = gradient boosting on three long-term spectrum statistics, fusion = sum.
set -u
export KDF_ROOT=${KDF_ROOT:-/workspace/kdf}
cd "$KDF_ROOT"
until grep -q "^EXIT" final2.log; do sleep 20; done
echo "### STAGE spectral branch: fit on all generators, score dev and eval"
python -u code/spec_branch.py fit gb all3
echo "### STAGE SSL ensemble: dev scores"
python -u code/score_det.py --tags xlsr_all2 wavlm_all2 --split dev --dump "$KDF_ROOT/ssl_dev_z.npz"
echo "### STAGE SSL ensemble: eval scores"
python -u code/score_det.py --tags xlsr_all2 wavlm_all2 --split eval --out "$KDF_ROOT/scores_hellcat_v2_ssl_only.csv" --dump "$KDF_ROOT/ssl_eval_z.npz"
echo "### STAGE fusion"
python -u code/fuse.py "$KDF_ROOT/ssl_eval_z.npz" "$KDF_ROOT/spec_eval_z.npz" "$KDF_ROOT/scores_hellcat_v2.csv"
echo "### STAGE organizers' evaluate.py (fused system)"
cd kdf-challenge && python evaluation/evaluate.py --protocol "$KDF_ROOT/data/protocol.csv" --scores "$KDF_ROOT/scores_hellcat_v2.csv" --name "Hellcat v2" --out "$KDF_ROOT/score_hellcat_v2.json"
echo "### ALL DONE"
