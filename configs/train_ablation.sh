#!/usr/bin/env bash
# Matched-control ablation on the 800/200 ablation split: Haar DWT vs max-pooling + 1x1x1 projection vs space-to-depth.
# Seeds 42, 1, 2 (three-run analysis); seeds 3, 4, 5 complete the six-run sensitivity analysis.
source "$(dirname "$0")/common.sh"
for D in dwt3d maxpool3d_matched space_to_depth; do
  for S in 42 1 2 3 4 5; do
    $PY -u scripts/train_brats.py --tag ${D}_s$S --seed $S --downsample $D "${RECIPE[@]}" \
        --train-ids splits/ablation_train.txt --oof-ids splits/ablation_heldout.txt --save-dir $CKPT/ablation/${D}_s$S
  done
done
