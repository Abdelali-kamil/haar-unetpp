#!/usr/bin/env bash
# Ablation runs: held-out first-fold cases (threshold only) and ds007045 (post-processing of the seed-42 Haar network:
# components, x1, ET minimum 200 voxels).
source "$(dirname "$0")/common.sh"
for D in dwt3d maxpool3d_matched space_to_depth; do for S in 42 1 2 3 4 5; do
  CK=$CKPT/ablation/${D}_s$S/${D}_s${S}_swa_final.pth; O=$OUT/ablation/${D}_s$S
  if [ "$D" = dwt3d ] && [ "$S" = 42 ]; then CK=$CKPT/five_fold/fold0/fold0_swa_final.pth; fi   # first-fold member of the five-fold model
  $PY scripts/evaluate_brats.py --partition train --cases splits/folds/fold0_heldout.txt --checkpoint $CK \
      --axis-order sitk --save-probs $O/heldout/probs --out-dir $O/heldout --tag heldout
  $PY scripts/score_probabilities.py --probs $O/heldout/probs --dataset brats2021 --cases splits/folds/fold0_heldout.txt --pp none --out $O/per_case_heldout.csv
  $PY scripts/predict_external.py $CK $O/ds007045
  $PY scripts/score_probabilities.py --probs $O/ds007045/probs --dataset ds007045 --cases splits/ds007045_cases.txt --pp components,1,200 --out $O/per_case_ds007045.csv
done; done
