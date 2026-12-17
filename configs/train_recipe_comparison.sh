#!/usr/bin/env bash
# Training-recipe comparison on the ablation split (Haar network, 200 held-out cases): the adopted recipe (= the seed-42 Haar
# ablation run) against (A) batch normalisation + AdamW, 400 epochs + 50 epochs of stochastic weight averaging, and
# (C) the same with binary cross-entropy + batch soft Dice. Results: results/recipe_comparison.json.
source "$(dirname "$0")/common.sh"
SPLIT=(--train-ids splits/ablation_train.txt --oof-ids splits/ablation_heldout.txt)
for ARM in A C; do
  LOSS=focal_dice; [ $ARM = C ] && LOSS=bce_batchdice
  $PY -u scripts/train_brats.py --epochs 400 --tag recipe$ARM --seed 42 --split-seed 42 --deep-supervision --downsample dwt3d \
      --base-filters 24 --no-val --num-workers 8 "${SPLIT[@]}" --batch-size 2 --accum-steps 4 --scheduler cosine --lr 2e-4 \
      --loss $LOSS --save-dir $CKPT/recipe/$ARM
  $PY -u scripts/train_swa.py --init $CKPT/recipe/$ARM/recipe${ARM}_last.pth --tag recipe$ARM --save-dir $CKPT/recipe/$ARM \
      --epochs 50 --lr 5e-5 --base-filters 24 "${SPLIT[@]}" --loss $LOSS
done
