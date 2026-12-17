#!/usr/bin/env python3
"""Score label maps of a compared method with the same metric code as our networks (brats_gbm.eval.metrics.score_case).

Prediction label conventions: "brats21" (1 NCR, 2 oedema, 4 ET; all methods except nnU-Net) or "nnunet_regions"
(nnU-Net trained on nested regions: 1 WT, 2 TC, 3 ET). References: BraTS 2021 (1/2/4) or ds007045 (1/2/3).
Usage: python baselines/score_labelmaps.py --pred DIR --convention brats21|nnunet_regions --dataset brats2021|ds007045
                                           --cases FILE --out CSV"""
import sys, argparse, pathlib, numpy as np, nibabel as nib, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from brats_gbm.eval.metrics import score_case                                # noqa: E402
from brats_gbm.paths import DS007045_DIR                                    # noqa: E402
from score_probabilities import load_gt_brats, gt_regions                    # noqa: E402


def regions(a, convention):
    if convention == "brats21": return np.stack([a == 4, (a == 1) | (a == 4), a > 0])
    if convention == "nnunet_regions": return np.stack([a == 3, (a == 2) | (a == 3), a >= 1])
    raise ValueError(convention)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pred", required=True); ap.add_argument("--convention", required=True)
    ap.add_argument("--dataset", required=True, choices=("brats2021", "ds007045")); ap.add_argument("--cases", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); ids = open(a.cases).read().split(); rows = []
    segs = pd.read_csv(DS007045_DIR / "cases.csv").set_index("case").seg if a.dataset == "ds007045" else None
    for x in ids:
        pred = regions(np.asarray(nib.load(str(pathlib.Path(a.pred) / f"{x}.nii.gz")).dataobj).astype(np.int16), a.convention)
        gt = load_gt_brats(x) if a.dataset == "brats2021" else gt_regions(segs[x])
        s = score_case(pred, gt); s["Patient_ID"] = x; rows.append(s)
    df = pd.DataFrame(rows); df["Dice_Mean"] = df[["Dice_ET", "Dice_TC", "Dice_WT"]].mean(1); df.to_csv(a.out, index=False)
    print(f"{len(df)} cases | mean Dice {df.Dice_Mean.mean():.4f}")


if __name__ == "__main__":
    main()
