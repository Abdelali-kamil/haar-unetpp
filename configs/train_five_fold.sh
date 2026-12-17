#!/usr/bin/env bash
# Five-fold model: one network per fold (800 training cases each); probabilities are averaged at inference.
source "$(dirname "$0")/common.sh"
for K in 0 1 2 3 4; do
  $PY -u scripts/train_brats.py --tag fold$K --seed 42 --downsample dwt3d "${RECIPE[@]}" \
      --train-ids splits/folds/fold${K}_train.txt --oof-ids splits/folds/fold${K}_heldout.txt --save-dir $CKPT/five_fold/fold$K
done
