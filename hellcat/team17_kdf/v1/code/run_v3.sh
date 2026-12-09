#!/usr/bin/env bash
# Hellcat / KDF version 3. Settings come from dev rounds 2-4: WavLM-large + XLS-R, all 18 generators, 6000 steps,
# paired crops, partial-residual fakes, channel augmentation, extra public bona fide speech with resynthesised copies.
set -u
export KDF_ROOT=${KDF_ROOT:-/workspace/kdf}
cd "$KDF_ROOT"
# fl_ko (FLEURS ko_kr train) was prepared beforehand with prep_xreal.py. The multilingual FLEURS set was dropped:
# its download did not fit on the disk.
echo "### STAGE copies of the new training speech (6 generators per file)"
python -u code/make_fakes_ext.py --gens all --xsets fl_ko --per_file 6 2>&1 | grep -E "^=== .*(new files|FAILED)" | grep -v pwg
echo "### STAGE wavlm_v3"
python -u code/train_det.py --tag wavlm_v3 --model microsoft/wavlm-large --steps 6000 --eval_every 3000 --paired --mix --aug --xsets zx libri fl_ko --ood ood_ko
echo "### STAGE xlsr_v3"
python -u code/train_det.py --tag xlsr_v3 --steps 6000 --eval_every 3000 --paired --mix --aug --xsets zx libri fl_ko --ood ood_ko
echo "### STAGE final scoring (variant chosen on the check set, then one pass over Eval)"
python -u code/final3.py wavlm_v3 xlsr_v3
echo "### STAGE evaluate.py"
cd kdf-challenge && python evaluation/evaluate.py --protocol "$KDF_ROOT/data/protocol.csv" --scores "$KDF_ROOT/scores_hellcat_v3.csv" --name "Hellcat v3" --out "$KDF_ROOT/score_hellcat_v3.json"
echo "### ALL DONE"
