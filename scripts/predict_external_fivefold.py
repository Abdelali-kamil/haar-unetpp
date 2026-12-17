#!/usr/bin/env python3
"""Five-fold model on the staged OpenNeuro ds007045 cohort: average of the five fold networks' probabilities.

Each member: architecture and input normalisation from its checkpoint, BraTS array order, 128^3 windows with stride 64,
8-flip TTA; member probabilities are rounded to float16 (as stored) before averaging. The averaged map is post-processed
with the setting selected on the out-of-fold predictions (scripts/select_postprocessing.py; paper: components, x1,
ET minimum 500 voxels), written as a label map (BraTS 2021 labels 1/2/4) and scored against the reference.
Usage: python scripts/predict_external_fivefold.py OUT_DIR --ckpts F0 F1 F2 F3 F4 --pp components,1,500"""
import sys, os, json, argparse, pathlib, numpy as np, nibabel as nib, pandas as pd, torch
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from brats_gbm.data.image import irm_min_max_preprocess, zscore_normalise   # noqa: E402
from brats_gbm.eval.inference import sliding_window_predict                  # noqa: E402
from brats_gbm.eval.metrics import score_case                                # noqa: E402
from brats_gbm.eval.ppselect import apply_pp                                 # noqa: E402
from brats_gbm.eval.stats import summarise_segmentation                      # noqa: E402
from brats_gbm.model import WaveletUNetPlusPlus                              # noqa: E402
from brats_gbm.paths import DS007045_DIR                                    # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--ckpts", nargs=5, required=True)
ap.add_argument("--pp", default="components,1,500", help='"none" or "wt_policy,multiplier,et_min_volume"')
ap.add_argument("--cases-csv", default=str(DS007045_DIR / "cases.csv")); ap.add_argument("--device", default="cuda")
args = ap.parse_args()
DEV = torch.device(args.device)
PP = "none" if args.pp == "none" else [args.pp.split(",")[0], int(args.pp.split(",")[1]), int(args.pp.split(",")[2])]


def load(ck_path):            # identical logic to evaluate_brats.py main()
    ck = torch.load(str(ck_path), map_location=DEV, weights_only=False); sd = ck.get("model_state", ck)
    cfg = ck.get("config", {}) or {}
    down = cfg.get("downsample") or {8: "dwt3d"}[sd["conv1_0.conv.0.weight"].shape[1] // sd["conv0_0.conv.0.weight"].shape[0]]
    bf = cfg.get("base_filters") or int(sd["conv0_0.conv.0.weight"].shape[0])
    nm = cfg.get("norm") or ("batch" if any(k.endswith("running_mean") for k in sd) else "instance")
    inorm = cfg.get("normalisation") or "minmax"
    m = WaveletUNetPlusPlus(in_channels=4, n_classes=3, downsample=down, deep_supervision=any(k.startswith("ds_heads.") for k in sd),
                            base_filters=bf, norm=nm).to(DEV)
    m.load_state_dict(next((ck[k] for k in ("model_state", "model_state_dict", "state_dict") if k in ck), ck), strict=True); m.eval()
    print(f"  {pathlib.Path(ck_path).name}: epoch {ck.get('epoch')} downsample={down} width={bf} norm={nm} input={inorm}", flush=True)
    return m, (zscore_normalise if inorm == "zscore" else irm_min_max_preprocess)


def member_prob(m, norm, paths):  # paths in BRATS_ORDER (t1, t1ce, t2, flair); axis order sitk, 8-flip TTA, stride 64
    img = np.stack([norm(nib.load(str(p)).get_fdata().astype(np.float32)) for p in paths])
    ps = sliding_window_predict(m, np.ascontiguousarray(img.transpose(0, 3, 2, 1)), DEV, use_tta=True, step_size=(64,) * 3)
    p = np.ascontiguousarray(np.asarray(ps).transpose(0, 3, 2, 1))
    return p.astype(np.float16).astype(np.float32)             # as the saved .npz files


def to_labels(reg):
    et, tc, wt = (np.asarray(x, bool) for x in reg); lab = np.zeros(et.shape, np.uint8)
    lab[wt] = 2; lab[tc] = 1; lab[et] = 4; return lab


def gt_regions(path):         # ds007045 labels (1 necrotic core, 2 oedema, 3 enhancing tumour)
    s = np.asarray(nib.load(path).dataobj).astype(np.int16); et = s == 3; tc = et | (s == 1); return np.stack([et, tc, tc | (s == 2)])


if __name__ == "__main__":
    OUT = pathlib.Path(args.out); PROBS = OUT / "probs"; MASKS = OUT / "masks"; PROBS.mkdir(parents=True, exist_ok=True); MASKS.mkdir(exist_ok=True)
    models = [load(c) for c in args.ckpts]
    cases = pd.read_csv(args.cases_csv); rows = []
    for i, r in enumerate(cases.itertuples(), 1):
        mp = MASKS / f"{r.case}.nii.gz"
        if mp.exists():
            lab = np.asarray(nib.load(mp).dataobj); pred = np.stack([lab == 4, (lab == 4) | (lab == 1), lab > 0])
        else:
            paths = (r.t1n, r.t1c, r.t2w, r.t2f)
            with torch.no_grad(): prob = sum(member_prob(m, n, paths) for m, n in models) / 5
            pred = np.asarray(apply_pp(prob, PP)).astype(bool); ref = nib.load(r.seg)
            np.savez_compressed(PROBS / f"{r.case}.npz", prob=prob.astype(np.float16))
            nib.save(nib.Nifti1Image(to_labels(pred), ref.affine, ref.header), str(mp) + ".tmp.nii.gz"); os.replace(str(mp) + ".tmp.nii.gz", mp)
        s = score_case(pred, gt_regions(r.seg)); s.update(Patient_ID=r.case); rows.append(s)
        print(f"  [{i}/{len(cases)}] {r.case} ET {s['Dice_ET']:.3f} TC {s['Dice_TC']:.3f} WT {s['Dice_WT']:.3f}", flush=True)
    df = pd.DataFrame(rows); df["Dice_Mean"] = df[["Dice_ET", "Dice_TC", "Dice_WT"]].mean(1)
    df.to_csv(OUT / "per_case.csv", index=False)
    summarise_segmentation(df, label="five_fold").to_csv(OUT / "summary.csv", index=False)
    print(json.dumps({"cases": len(df), "mean_dice": float(df.Dice_Mean.mean()), "pp": PP}))
