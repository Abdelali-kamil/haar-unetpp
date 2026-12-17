#!/usr/bin/env bash
# Single network: probabilities on validation, test and ds007045; post-processing chosen on validation; scoring.
source "$(dirname "$0")/common.sh"
CK=$CKPT/single_network/single_network_swa_final.pth; O=$OUT/single_network
for P in val test; do
  $PY scripts/evaluate_brats.py --partition internal_validation --cases splits/brats2021_$P.txt --checkpoint $CK \
      --axis-order sitk --save-probs $O/$P/probs --out-dir $O/$P --tag single_$P
done
$PY scripts/select_postprocessing.py --probs $O/val/probs --cases splits/brats2021_val.txt --out $O/pp_val.json   # -> components,1,100
$PY scripts/predict_external.py $CK $O/ds007045
$PY scripts/score_probabilities.py --probs $O/test/probs --dataset brats2021 --cases splits/brats2021_test.txt --pp $O/pp_val.json --out $O/per_case_brats2021_test.csv
$PY scripts/score_probabilities.py --probs $O/ds007045/probs --dataset ds007045 --cases splits/ds007045_cases.txt --pp $O/pp_val.json --out $O/per_case_ds007045.csv
