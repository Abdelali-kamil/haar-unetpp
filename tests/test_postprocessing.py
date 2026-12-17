"""Post-processing: the fast grid evaluation equals explicit post-processing + Dice for all 30 settings, and
apply_pp reproduces the external-ablation setting (components, x1, ET >= 200) of brats_gbm.eval.postprocess."""
import pathlib, sys
import numpy as np
from scipy import ndimage
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from brats_gbm.eval import postprocess as pp, ppselect as ps   # noqa: E402


def random_case(seed):
    rng = np.random.default_rng(seed); shape = (40, 40, 40)
    base = ndimage.gaussian_filter(rng.random((3,) + shape), 2)
    prob = np.clip((base - base.mean()) * 25 + rng.normal(0.3, 0.25, (3,) + shape), 0, 1).astype(np.float32)
    prob[1] = np.maximum(prob[1], prob[0]); prob[2] = np.maximum(prob[2], prob[1])
    gt = prob > rng.uniform(0.35, 0.65); gt[1] |= gt[0]; gt[2] |= gt[1]
    return prob, gt


def test_fast_grid_equals_explicit_postprocessing():
    for seed in range(4):
        prob, gt = random_case(seed); fast = ps.fast_grid(prob, gt)
        for setting, f in zip(ps.GRID, fast):
            slow = ps.dice_only(ps.post(prob, *setting), gt)
            assert all(abs(slow[k] - f[k]) < 1e-12 for k in slow), (seed, setting)


def test_apply_pp_matches_postprocess():
    for seed in range(3):
        prob, _ = random_case(seed)
        a = np.asarray(ps.apply_pp(prob, ["components", 1, 200])).astype(bool)
        b = np.asarray(pp.postprocess(prob, 0.5, 0.5, 0.5, wt_policy="components", et_policy="min_volume", et_min_volume=200)).astype(bool)
        assert (a == b).all()
        assert (np.asarray(ps.apply_pp(prob, "none")).astype(bool) == np.asarray(pp.apply_thresholds(prob, 0.5, 0.5, 0.5)).astype(bool)).all()
