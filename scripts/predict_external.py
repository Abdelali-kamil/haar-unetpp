#!/usr/bin/env python3
"""Probability maps of ONE checkpoint on the staged OpenNeuro ds007045 cohort (single network or one ablation run).

Inference as for BraTS 2021: architecture and input normalisation read from the checkpoint; inputs (t1, t1ce, t2, flair)
in the BraTS array order (sitk axis order); Gaussian-blended 128^3 sliding windows with stride 64; 8-flip TTA. Writes one
probability map per case (<out>/probs/<case>.npz, key "prob", channels ET/TC/WT): float16 by default (single network), float32
with --prob-dtype float32 (ablation runs, whose external scores were computed from float32 probabilities). Post-processing
and scoring are separate: scripts/score_probabilities.py.
Usage: python scripts/predict_external.py CHECKPOINT OUT_DIR [--cases-csv $DS007045_DIR/cases.csv] [--prob-dtype float32]"""
import sys, argparse, pathlib, zipfile, numpy as np, nibabel as nib, pandas as pd, torch
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from brats_gbm.data.image import irm_min_max_preprocess, zscore_normalise   # noqa: E402
from brats_gbm.eval.inference import sliding_window_predict                  # noqa: E402
from brats_gbm.model import WaveletUNetPlusPlus                              # noqa: E402
from brats_gbm.paths import DS007045_DIR                                    # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("out")
ap.add_argument("--cases-csv", default=str(DS007045_DIR / "cases.csv")); ap.add_argument("--device", default="cuda")
ap.add_argument("--prob-dtype", default="float16", choices=("float16", "float32"), help="storage precision of the saved probabilities")
args = ap.parse_args(); ckpt = args.ckpt
DEVICE = torch.device(args.device); STEP = 64
OUT = pathlib.Path(args.out); (OUT / "probs").mkdir(parents=True, exist_ok=True)
# ---- model (same logic as scripts/evaluate_brats.py) ----
ck = torch.load(ckpt, map_location=DEVICE, weights_only=False)
_sd = ck.get("model_state", ck) if isinstance(ck, dict) else ck
_ds = any(k.startswith("ds_heads.") for k in _sd)
_cfg = ck.get("config", {}) if isinstance(ck, dict) else {}
_down = _cfg.get("downsample") if isinstance(_cfg, dict) else None
if not _down:
    _w = _sd["conv1_0.conv.0.weight"].shape[1] // _sd["conv0_0.conv.0.weight"].shape[0]; _down = {8: "dwt3d"}[_w]
_bf = (_cfg.get("base_filters") if isinstance(_cfg, dict) else None) or int(_sd["conv0_0.conv.0.weight"].shape[0])
_norm = (_cfg.get("norm") if isinstance(_cfg, dict) else None) or ("batch" if any(k.endswith("running_mean") for k in _sd) else "instance")
_inorm = (_cfg.get("normalisation") if isinstance(_cfg, dict) else None) or "minmax"
NORMALISER = zscore_normalise if _inorm == "zscore" else irm_min_max_preprocess
model = WaveletUNetPlusPlus(in_channels=4, n_classes=3, downsample=_down, deep_supervision=_ds, base_filters=_bf, norm=_norm).to(DEVICE)
sd = next((ck[k] for k in ("model_state", "model_state_dict", "state_dict") if k in ck), ck) if isinstance(ck, dict) else ck
model.load_state_dict(sd, strict=True); model.eval()

def stored_dtype(f):   # dtype of the saved "prob" array, read from the .npy header only
    with zipfile.ZipFile(f) as z, z.open("prob.npy") as h:
        major, _ = np.lib.format.read_magic(h)
        return (np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0)(h)[2]

cases = pd.read_csv(args.cases_csv)
with torch.no_grad():
    for i, r in enumerate(cases.itertuples(), 1):
        f = OUT / "probs" / f"{r.case}.npz"
        if f.exists():   # reuse a saved map only if it has the requested precision
            if stored_dtype(f) != np.dtype(args.prob_dtype):
                sys.exit(f"{f} holds {stored_dtype(f)} probabilities, but --prob-dtype {args.prob_dtype} was requested; use a new OUT_DIR")
            continue
        img = np.stack([NORMALISER(nib.load(p).get_fdata().astype(np.float32)) for p in (r.t1n, r.t1c, r.t2w, r.t2f)])
        prob_s = sliding_window_predict(model, np.ascontiguousarray(img.transpose(0, 3, 2, 1)), DEVICE, use_tta=True, step_size=(STEP,) * 3)
        prob = np.ascontiguousarray(np.asarray(prob_s).transpose(0, 3, 2, 1))
        np.savez_compressed(f, prob=np.asarray(prob, dtype=np.float16 if args.prob_dtype == "float16" else np.float32))
        print(f"  [{i}/{len(cases)}] {r.case}", flush=True)
