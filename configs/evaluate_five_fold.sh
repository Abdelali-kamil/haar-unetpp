#!/usr/bin/env bash
# Five-fold model: out-of-fold probabilities of each fold network -> post-processing selection on the 1,000 OOF cases;
# then the averaged five-network prediction on ds007045.
source "$(dirname "$0")/common.sh"
O=$OUT/five_fold; CKS=()
for K in 0 1 2 3 4; do
  CK=$CKPT/five_fold/fold$K/fold${K}_swa_final.pth; CKS+=($CK)
  $PY scripts/evaluate_brats.py --partition train --cases splits/folds/fold${K}_heldout.txt --checkpoint $CK \
      --axis-order sitk --save-probs $O/oof/fold$K --out-dir $O/oof --tag oof$K
done
$PY scripts/select_postprocessing.py --probs $O/oof/fold{0,1,2,3,4} --cases splits/folds/fold{0,1,2,3,4}_heldout.txt --out $O/pp_oof.json   # -> components,1,500
$PY scripts/predict_external_fivefold.py $O/ds007045 --ckpts "${CKS[@]}" --pp components,1,500
