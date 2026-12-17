#!/usr/bin/env bash
# Matched-control ablation on the first fold: Haar DWT vs max-pooling + 1x1x1 projection vs space-to-depth.
# Seeds 42, 1, 2 (three-run analysis); seeds 3, 4, 5 complete the six-run sensitivity analysis.
# The seed-42 Haar run is the first-fold member of the five-fold model (configs/train_five_fold.sh); it is not
# trained again here, and configs/evaluate_ablation.sh uses that checkpoint.
source "$(dirname "$0")/common.sh"
for D in dwt3d maxpool3d_matched space_to_depth; do
  for S in 42 1 2 3 4 5; do
    if [ "$D" = dwt3d ] && [ "$S" = 42 ]; then continue; fi
    $PY -u scripts/train_brats.py --tag ${D}_s$S --seed $S --downsample $D "${RECIPE[@]}" \
        --train-ids splits/folds/fold0_train.txt --oof-ids splits/folds/fold0_heldout.txt --save-dir $CKPT/ablation/${D}_s$S
  done
done
