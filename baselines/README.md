# Compared methods

All eight methods were retrained by us on the same 1,000 BraTS 2021 training cases (`splits/brats2021_train.txt`).
The 126 validation cases (`splits/brats2021_val.txt`) were used where a method's recipe requires validation.
Each single-network result is one completed training run. Every method was scored with the same metric code
(`brats_gbm/eval/metrics.py`, via `baselines/score_labelmaps.py` or `scripts/score_probabilities.py`).
Apart from `monai_brats21/` (a modified copy of the MONAI BRATS21 pipeline, Apache-2.0), the official code of the compared
methods is not redistributed here. Clone each repository at the pinned commit and apply our changes.

| Method | Official code (pinned commit) | Licence | Our changes | Inference |
|---|---|---|---|---|
| nnU-Net | [MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet) `ded2aa3a4c81` | Apache-2.0 | none (3d_fullres, region-based BraTS labels; one model on all 1,000 cases, plus five folds on `splits/folds/`) | nnU-Net default (mirroring TTA) |
| Swin UNETR | [Project-MONAI/research-contributions](https://github.com/Project-MONAI/research-contributions) `21ed8e57c725`, `SwinUNETR/BRATS21` | Apache-2.0 | data list `monai_brats21/jsons/brats2021_train1000_val126.json` | no TTA, no post-processing |
| SegResNet, UNETR, 3D U-Net | same MONAI BRATS21 pipeline; networks from the authors' implementations | Apache-2.0 / MIT | `monai_brats21/` (`main.py --model_name segresnet\|unetr\|unet3d`, `models_extra3.py`); 3D U-Net and UNETR trained in full precision | no TTA, no post-processing |
| Henry et al. | [lescientifik/open_brats2020](https://github.com/lescientifik/open_brats2020) `e5f98961328a` | none stated | one inference correction, described in `henry_et_al/corrections.txt` | authors' TTA |
| TransBTS | [Wenxuan-1119/TransBTS](https://github.com/Wenxuan-1119/TransBTS) `7dcfc31` | Apache-2.0 | `transbts/patches_vs_7dcfc31.diff`; loss `--criterion softmax_dice2` (the authors' background-inclusive Dice) | authors' TTA |
| nnFormer | [282857341/nnFormer](https://github.com/282857341/nnFormer) `d48aaeb` | MIT | `nnformer/patches_vs_d48aaeb.diff` (trained from scratch, our fixed split); data conversion `nnformer/convert_to_nnformer.py`, `nnformer/nnformer_io.py` | authors' TTA |

`monai_brats21/` is a modified copy of the MONAI research-contributions BRATS21 pipeline (Apache-2.0, see its README).

## Scoring the compared methods

```bash
# label maps of a method on the BraTS 2021 test set or on the staged ds007045 cohort
python baselines/score_labelmaps.py --pred PRED_DIR --convention brats21 --dataset brats2021 \
       --cases splits/brats2021_test.txt --out per_case.csv
python baselines/score_labelmaps.py --pred PRED_DIR --convention nnunet_regions --dataset ds007045 \
       --cases splits/ds007045_cases.txt --out per_case.csv        # nnU-Net uses region labels
```

The per-case results of all methods used in the paper are in `results/per_case/`.
