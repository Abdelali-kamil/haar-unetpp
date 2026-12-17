"""Grad-CAM maps for Figure 5 (Selvaraju et al. 2017; segmentation variant, Vinogradova et al. 2020).

Cases: the BraTS 2021 test cases whose mean Dice is closest to the 25th, 50th and 75th percentiles of the per-case mean
Dice (results/per_case/brats2021_test/haar_unetpp_single.csv). Input as in scripts/evaluate_brats.py (t1, t1ce, t2,
flair; percentile min-max; (z, y, x) axis order). For each case: one 128^3 window centred on the predicted whole tumour
(from the saved test probabilities), no TTA or post-processing. Target per region = sum of its logits over voxels with
probability > 0.5. The feature maps of the last decoder node x^{0,4} (input resolution) are weighted by their spatially
averaged gradients; the sum is rectified and divided by its maximum. Runs on the CPU.
Inputs: SINGLE_NET_CKPT (trained network), SINGLE_NET_PROBS (BraTS 2021 test probabilities written by
configs/evaluate_single_network.sh) and BRATS2021_DIR. Output: GRADCAM_OUT (default outputs/gradcam)/<case>.npz.
Usage: python scripts/gradcam.py   (then python scripts/figures/fig5_gradcam.py)"""
import os, sys
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, nibabel as nib, torch
from scipy.ndimage import center_of_mass
from brats_gbm.data.image import irm_min_max_preprocess  # noqa: E402
from brats_gbm.model import WaveletUNetPlusPlus  # noqa: E402
from brats_gbm.paths import BRATS_DIR  # noqa: E402

LAYER = "conv0_4"                                    # decoder node x^{0,4}
REGIONS = ["ET", "TC", "WT"]
CKPT = Path(os.environ.get("SINGLE_NET_CKPT", ROOT / "checkpoints/single_network/single_network_swa_final.pth"))
PROBS = Path(os.environ.get("SINGLE_NET_PROBS", ROOT / "outputs/single_network/test/probs"))
OUT = Path(os.environ.get("GRADCAM_OUT", ROOT / "outputs/gradcam"))
SCORES = ROOT / "results/per_case/brats2021_test/haar_unetpp_single.csv"


def select_cases():
    m = pd.read_csv(SCORES, index_col="Patient_ID").Dice_Mean
    return [(q, (m - m.quantile(q)).abs().idxmin()) for q in (.25, .5, .75)]


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    ck = torch.load(CKPT, map_location="cpu", weights_only=False); sd = ck.get("model_state", ck); cfg = ck.get("config", {}) or {}
    model = WaveletUNetPlusPlus(in_channels=4, n_classes=3, downsample=cfg.get("downsample", "dwt3d"),
                                deep_supervision=any(k.startswith("ds_heads.") for k in sd),
                                base_filters=cfg.get("base_filters", 24), norm=cfg.get("norm", "group"))
    model.load_state_dict(sd, strict=True); model.eval()
    store = {}

    def hook(module, args, out):
        if out.requires_grad: out.retain_grad()
        store["a"] = out
    getattr(model, LAYER).register_forward_hook(hook)
    OUT.mkdir(parents=True, exist_ok=True)
    for q, key in select_cases():
        d = BRATS_DIR / key
        img = np.stack([irm_min_max_preprocess(nib.load(str(d / f"{key}_{m}.nii.gz")).get_fdata().astype(np.float32))
                        for m in ("t1", "t1ce", "t2", "flair")])
        wt = np.load(PROBS / f"{key}.npz")["prob"][2].astype(np.float32) > .5
        start = np.clip(np.rint(np.array(center_of_mass(wt))).astype(int) - 64, 0, np.array(wt.shape) - 128)
        box = tuple(slice(i, i + 128) for i in start)
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(0, 3, 2, 1)[(slice(None),) + box[::-1]])).float().unsqueeze(0)
        maps = {}
        for c, name in enumerate(REGIONS):
            logits = model(x)
            logits = logits[-1] if isinstance(logits, (list, tuple)) else logits
            mask = (torch.sigmoid(logits[0, c]) > .5).detach(); assert mask.any(), (key, name)
            model.zero_grad(); (logits[0, c] * mask).sum().backward()
            a = store["a"]
            cam = torch.relu((a.detach() * a.grad.mean(dim=(2, 3, 4), keepdim=True)).sum(1))[0]
            peak = float(cam.max()); cam = cam / peak if peak > 0 else cam
            full = np.zeros(wt.shape, np.float32); full[box] = cam.numpy().transpose(2, 1, 0)
            maps[name] = full
        np.savez_compressed(OUT / f"{key}.npz", **maps)
        print(f"P{int(q * 100)} {key}: maps written to {OUT / (key + '.npz')}", flush=True)


if __name__ == "__main__":
    main()
