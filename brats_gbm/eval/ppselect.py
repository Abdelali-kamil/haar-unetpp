"""Post-processing grid and selection helpers.

The 30 post-processing settings are all combinations of WT component retention ("components" or "largest"), a
component-size multiplier (1, 5 or 20 times the base minimum sizes 5/20/50 voxels for ET/TC/WT) and an ET minimum
volume (0, 100, 200, 500 or 1,000 voxels; 0 disables ET relabelling). "none" means thresholding at 0.5 only.
Selection rule (scripts/select_postprocessing.py): highest mean Dice on held-out data; among settings within 0.001
of the best, thresholding alone if eligible, otherwise the lowest mean HD95 (undefined distances skipped per region).
"""
import itertools
import numpy as np
from brats_gbm.eval import postprocess as pp
from brats_gbm.eval.metrics import score_case, dice_score

GRID = list(itertools.product(("components", "largest"), (1, 5, 20), (0, 100, 200, 500, 1000)))
ORIG = dict(pp.MIN_VOXELS)


def post(prob, wt, mult, et):
    pp.MIN_VOXELS = {k: v * mult for k, v in ORIG.items()}
    out = pp.postprocess(prob, 0.5, 0.5, 0.5, wt_policy=wt, et_policy="none" if et == 0 else "min_volume", et_min_volume=max(et, 1))
    pp.MIN_VOXELS = dict(ORIG); return out


def dice_only(m, gt):
    d = {f"Dice_{r}": dice_score(m[i], gt[i]) for i, r in enumerate(("ET", "TC", "WT"))}
    d["Dice_Mean"] = float(np.mean(list(d.values()))); return d


def fast_grid(prob, gt):
    """Dice of post(prob, *g) for every g in GRID, computed exactly but without repeating work:
    each region is labelled once (components are only ever removed whole, so the floors x1/x5/x20 and the largest-WT rule
    select among the same labelled components, in the same raster order as a relabelling would give), and the ET rule
    changes only the ET channel. Equal to post() followed by dice_only() (tests/test_postprocessing.py)."""
    from scipy import ndimage
    base = pp.enforce_hierarchy(pp.apply_thresholds(prob, 0.5, 0.5, 0.5))
    lab = []
    for i, r in enumerate(("ET", "TC", "WT")):
        if base[i].any():
            l, n = ndimage.label(base[i]); sz = ndimage.sum(base[i], l, range(1, n + 1)) if n else np.zeros(0)
        else:
            l, n, sz = None, 0, np.zeros(0)
        lab.append((l, n, np.asarray(sz)))
    gt_et_empty = not gt[0].any(); out = {}
    for mult in (1, 5, 20):
        cleaned = []
        for i, r in enumerate(("ET", "TC", "WT")):
            l, n, sz = lab[i]
            if n == 0:
                cleaned.append((base[i].copy(), np.zeros(0, dtype=int))); continue
            keep = np.flatnonzero(sz >= ORIG[r] * mult) + 1
            if keep.size == 0: keep = np.array([int(np.argmax(sz)) + 1])
            lut = np.zeros(n + 1, bool); lut[keep] = True; cleaned.append((lut[l], keep))
        for wt in ("components", "largest"):
            pred = np.stack([c[0] for c in cleaned])
            if wt == "largest" and pred[2].any():
                l, n, sz = lab[2]; keep = cleaned[2][1]
                if keep.size > 1:
                    best = keep[int(np.argmax(sz[keep - 1]))]; pred[2] = l == best
            pred = pp.enforce_hierarchy(pred)
            d_tc, d_wt = dice_score(pred[1], gt[1]), dice_score(pred[2], gt[2]); d_et0 = dice_score(pred[0], gt[0])
            et_sum = int(pred[0].sum())
            for et in (0, 100, 200, 500, 1000):
                d_et = (1.0 if gt_et_empty else 0.0) if (et > 0 and 0 < et_sum < et) else d_et0
                out[(wt, mult, et)] = {"Dice_ET": d_et, "Dice_TC": d_tc, "Dice_WT": d_wt, "Dice_Mean": float(np.mean([d_et, d_tc, d_wt]))}
    return [out[g] for g in GRID]


def apply_pp(prob, setting):
    """setting = "none" (threshold > 0.5 only) or [wt_policy, floor_mult, et_min_volume]."""
    if setting == "none": return pp.apply_thresholds(prob, 0.5, 0.5, 0.5)
    wt, mult, et = setting; return post(prob, wt, int(mult), int(et))


def hd95_mean(rows):
    """per-region mean HD95 (NaN skipped), then the mean of the three."""
    import pandas as pd
    d = pd.DataFrame(rows)[["HD95_ET", "HD95_TC", "HD95_WT"]].astype(float); return float(d.mean(skipna=True).mean())

