#!/usr/bin/env python3
"""Select the post-processing setting on held-out BraTS 2021 data.

Candidates: thresholding alone ("none") and the 30 settings of brats_gbm/eval/ppselect.py. Rule: highest mean Dice;
among settings within 0.001 of the best, "none" if it is eligible, otherwise the lowest mean HD95 (undefined distances
skipped per region). In the paper: single network -> the 126 validation cases (choice: components, x1, ET 100);
five-fold model -> the 1,000 out-of-fold predictions, each case predicted by the fold network that did not train on it
(choice: components, x1, ET 500). Test cases are never read.
Usage:
  single network : python scripts/select_postprocessing.py --probs VAL_PROBS --cases splits/brats2021_val.txt --out pp_val.json
  five-fold model: python scripts/select_postprocessing.py --probs F0 F1 F2 F3 F4 --cases splits/folds/fold{0..4}_heldout.txt --out pp_oof.json"""
import sys, json, argparse, pathlib, numpy as np
from concurrent.futures import ProcessPoolExecutor
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from brats_gbm.eval import ppselect as ps                                    # noqa: E402
from brats_gbm.eval.metrics import score_case                                # noqa: E402
from brats_gbm.paths import SPLITS_DIR                                       # noqa: E402
from score_probabilities import load_prob, load_gt_brats                     # noqa: E402


def case_scores(args):
    d, case = args; p = load_prob(d, case); gt = load_gt_brats(case)
    return [ps.dice_only(ps.apply_pp(p, "none"), gt)] + ps.fast_grid(p, gt)


def case_full(args):
    d, case, settings = args; p = load_prob(d, case); gt = load_gt_brats(case)
    return [score_case(ps.apply_pp(p, s), gt) for s in settings]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--probs", nargs="+", required=True); ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args()
    assert len(a.probs) == len(a.cases), "one case list per probability folder"
    test = set(open(SPLITS_DIR / "brats2021_test.txt").read().split()); jobs = []
    for d, f in zip(a.probs, a.cases):
        ids = open(f).read().split(); have = {x.stem for x in pathlib.Path(d).glob("*.npz")}
        assert set(ids) <= have, f"{len(set(ids) - have)} predictions missing in {d}"
        assert not set(ids) & test, "a test case is in the selection data"
        jobs += [(str(d), x) for x in ids]
    with ProcessPoolExecutor(a.workers) as ex: res = list(ex.map(case_scores, jobs, chunksize=2))
    names = ["none"] + [list(g) for g in ps.GRID]; assert len(names) == 31, len(names)
    mean = [float(np.mean([r[i]["Dice_Mean"] for r in res])) for i in range(len(names))]
    top = max(mean); tie = [i for i, m in enumerate(mean) if m >= top - 0.001]
    if 0 in tie:
        choice, hd = "none", None
    else:
        settings = [names[i] for i in tie]
        with ProcessPoolExecutor(a.workers) as ex: full = list(ex.map(case_full, [(dd, x, settings) for dd, x in jobs], chunksize=2))
        hd = {json.dumps(s): ps.hd95_mean([f[j] for f in full]) for j, s in enumerate(settings)}
        choice = min(settings, key=lambda s: hd[json.dumps(s)])
    out = dict(n_cases=len(jobs), choice=choice, top_mean_dice=top, tie_set=[names[i] for i in tie], tie_hd95=hd,
               none_mean_dice=mean[0], all_settings={json.dumps(s): m for s, m in zip(names, mean)})
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"{len(jobs)} cases: no post-processing {mean[0]:.4f}  top {top:.4f}  tie set {len(tie)}  -> choice {choice}")


if __name__ == "__main__":
    main()
