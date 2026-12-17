#!/usr/bin/env python3
"""Score saved probability maps: post-processing setting -> per-case Dice and HD95 (ET, TC, WT).

BraTS 2021: references from $BRATS2021_DIR/<case>/<case>_seg.nii.gz (labels 1 NCR, 2 oedema, 4 ET).
ds007045:   references from the staged cohort (cases.csv; labels 1 NCR, 2 oedema, 3 ET).
Undefined HD95 (exactly one empty mask) is written as NaN; the paper's HD95* replaces it by 373.13 mm
(scripts/reproduce_results.py). Single network in the paper: setting components,1,100 (chosen on validation).
Usage: python scripts/score_probabilities.py --probs DIR --dataset brats2021|ds007045 [--cases FILE] --pp SETTING --out CSV"""
import sys, json, argparse, pathlib, numpy as np, nibabel as nib, pandas as pd
from concurrent.futures import ProcessPoolExecutor
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from brats_gbm.eval.metrics import score_case                                # noqa: E402
from brats_gbm.eval.ppselect import apply_pp                                 # noqa: E402
from brats_gbm.paths import BRATS_DIR, DS007045_DIR                         # noqa: E402


def parse_pp(s):
    if s == "none": return "none"
    if s.endswith(".json"): return json.loads(pathlib.Path(s).read_text())["choice"]
    w, m, e = s.split(","); return [w, int(m), int(e)]


def load_prob(d, case): return np.load(pathlib.Path(d) / f"{case}.npz")["prob"].astype(np.float32)


def load_gt_brats(case):      # BraTS 2021 labels
    m = nib.load(str(BRATS_DIR / case / f"{case}_seg.nii.gz")).get_fdata()
    et = m == 4; tc = np.logical_or(m == 4, m == 1); wt = np.logical_or(tc, m == 2); return np.stack([et, tc, wt])


def gt_regions(path):         # ds007045 labels (1 necrotic core, 2 oedema, 3 enhancing tumour)
    s = np.asarray(nib.load(path).dataobj).astype(np.int16); et = s == 3; tc = et | (s == 1); return np.stack([et, tc, tc | (s == 2)])


def one_brats(a):
    d, case, setting = a; p = load_prob(d, case)
    s = score_case(apply_pp(p, setting), load_gt_brats(case)); s["Patient_ID"] = case; return s


def one_ext(a):
    d, case, seg, setting = a; p = load_prob(d, case)
    s = score_case(np.asarray(apply_pp(p, setting)).astype(bool), gt_regions(seg)); s["Patient_ID"] = case; return s


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--probs", required=True); ap.add_argument("--dataset", required=True, choices=("brats2021", "ds007045"))
    ap.add_argument("--cases", default=None, help="case list (default: all .npz files in --probs)"); ap.add_argument("--pp", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    setting = parse_pp(a.pp); d = pathlib.Path(a.probs)
    ids = open(a.cases).read().split() if a.cases else sorted(f.stem for f in d.glob("*.npz"))
    if a.dataset == "brats2021":
        jobs, fn = [(str(d), x, setting) for x in ids], one_brats
    else:
        cases = pd.read_csv(DS007045_DIR / "cases.csv").set_index("case")
        jobs, fn = [(str(d), x, cases.loc[x, "seg"], setting) for x in ids], one_ext
    with ProcessPoolExecutor(a.workers) as ex: rows = list(ex.map(fn, jobs, chunksize=2))
    df = pd.DataFrame(rows); df["Dice_Mean"] = df[["Dice_ET", "Dice_TC", "Dice_WT"]].mean(1); df.to_csv(a.out, index=False)
    print(f"{len(df)} cases | post-processing {setting} | mean Dice {df.Dice_Mean.mean():.4f}")


if __name__ == "__main__":
    main()
