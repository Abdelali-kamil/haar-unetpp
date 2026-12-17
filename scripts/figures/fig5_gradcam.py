"""Figure 5: segmentation and Grad-CAM examples on three BraTS 2021 test cases (cases and maps from scripts/gradcam.py).

Columns: axial T1ce slice with the largest reference WT area, reference, our prediction (paper post-processing) with its
mean Dice, and Grad-CAM for ET, TC and WT at the last decoder node x^{0,4}, shown with the jet colour map at alpha 0.5;
maps are not thresholded or smoothed. Every displayed Dice is checked against results/per_case.
Usage: python scripts/figures/fig5_gradcam.py [OUT_STEM]   (default outputs/fig5 -> .pdf and .png)"""
import os, sys, json
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd, nibabel as nib
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from brats_gbm.eval.ppselect import apply_pp  # noqa: E402
from brats_gbm.paths import BRATS_DIR  # noqa: E402
import gradcam as g  # noqa: E402   (case-selection rule and paths; nothing is recomputed)

sc = pd.read_csv(g.SCORES, index_col="Patient_ID")
SETTING = json.loads((ROOT / "results/postprocessing_choices.json").read_text())["single_network_validation"]["choice"]
COL = {1: (0.85, 0.37, 0.01), 2: (0.35, 0.70, 0.90), 4: (0.94, 0.89, 0.26)}          # necrotic core, oedema, enhancing tumour
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42})


def case_data(key):
    d = BRATS_DIR / key
    t1c = np.asarray(nib.load(str(d / f"{key}_t1ce.nii.gz")).dataobj, np.float32)
    seg = np.asarray(nib.load(str(d / f"{key}_seg.nii.gz")).dataobj).astype(np.int16)
    prob = np.load(g.PROBS / f"{key}.npz")["prob"].astype(np.float32)
    pred = np.asarray(apply_pp(prob, SETTING)).astype(bool)                              # [ET, TC, WT]
    ref = [seg == 4, (seg == 1) | (seg == 4), seg > 0]
    def dice(a, b):
        s = a.sum() + b.sum(); return 1.0 if s == 0 else 2 * (a & b).sum() / s
    mean = float(np.mean([dice(a, b) for a, b in zip(pred, ref)])); assert abs(mean - sc.loc[key, "Dice_Mean"]) < 1e-9, (key, mean)
    z = int((seg > 0).sum((0, 1)).argmax())
    lab_pred = np.where(pred[0], 4, np.where(pred[1], 1, np.where(pred[2], 2, 0)))
    ys, xs = np.where((seg[:, :, z] > 0) | lab_pred[:, :, z] > 0)
    c = np.array([ys.mean(), xs.mean()]).round().astype(int); half = int(max(np.ptp(ys), np.ptp(xs)) * 0.75 / 2) + 12; half = min(max(half, 40), 100)
    x0 = int(np.clip(c[0] - half, 0, t1c.shape[0] - 2 * half)); y0 = int(np.clip(c[1] - half, 0, t1c.shape[1] - 2 * half))
    crop = lambda a: a[x0:x0 + 2 * half, y0:y0 + 2 * half]
    img = t1c[:, :, z]; img = np.clip(img / np.percentile(img[img > 0], 99.5), 0, 1)
    return dict(z=z, img=crop(img), ref=crop(seg[:, :, z]), pred=crop(lab_pred[:, :, z]), mean=mean, crop=crop)


def seg_rgba(lab):
    rgba = np.zeros(lab.shape + (4,))
    for v, col in COL.items(): rgba[lab == v] = col + (.62,)
    return rgba


def heat(ax, cd, key, region):
    m = np.load(g.OUT / f"{key}.npz")[region]
    ax.imshow(cd["img"].T, cmap="gray", origin="lower", vmin=0, vmax=1)
    if m.max() > 0:
        ax.imshow(cd["crop"](m[:, :, cd["z"]]).T, cmap="jet", origin="lower", vmin=0, vmax=1, alpha=.5)
    else:
        ax.text(.5, .5, "no positive\ncontribution", transform=ax.transAxes, ha="center", va="center", fontsize=5, color="w")
    ax.set_axis_off()


def main():
    stem = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs/fig5"; stem.parent.mkdir(parents=True, exist_ok=True)
    cases = g.select_cases()
    W = 122.0; size, step, rowstep, H = 18.6, 19.2, 23.0, 84.0; left0 = 6.8
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=300)
    titles = ["T1ce", "Reference", "Ours", "Grad-CAM ET", "Grad-CAM TC", "Grad-CAM WT"]
    for i, (q, key) in enumerate(cases):
        cd = case_data(key); row_y = H - 5 - size - i * rowstep
        fig.text(3.15 / W, (row_y + size / 2) / H, f"P{int(q * 100)}", va="center", ha="center", rotation=90, weight="bold", fontsize=8)
        for j, title in enumerate(titles):
            left = left0 + j * step; ax = fig.add_axes([left / W, row_y / H, size / W, size / H]); ax.set_axis_off()
            if i == 0: fig.text((left + size / 2) / W, (H - 2.45) / H, title, fontsize=7.05, weight="bold", va="center", ha="center")
            if j < 3:
                ax.imshow(cd["img"].T, cmap="gray", origin="lower", vmin=0, vmax=1)
                if j: ax.imshow(np.transpose(seg_rgba(cd["ref"] if j == 1 else cd["pred"]), (1, 0, 2)), origin="lower")
                if j == 2: fig.text((left + size / 2) / W, (row_y - 2.0) / H, f"{cd['mean']:.3f}", ha="center", va="center", fontsize=8)
            else:
                heat(ax, cd, key, ["ET", "TC", "WT"][j - 3])
    legend = [Patch(fc=COL[1], label="Necrotic core"), Patch(fc=COL[2], label="Oedema"), Patch(fc=COL[4], label="Enhancing tumour")]
    seg_c = left0 + (2 * step + size) / 2
    fig.legend(handles=legend, frameon=False, loc="center", ncol=3, bbox_to_anchor=(seg_c / W, 5.6 / H), fontsize=6.9, handletextpad=.4, handlelength=1.1, columnspacing=.9)
    g0 = left0 + 3 * step; g1 = left0 + 5 * step + size; bw = .62 * (g1 - g0); bx = g0 + (g1 - g0 - bw) / 2
    fig.text(((g0 + g1) / 2) / W, 9.0 / H, "Grad-CAM at $x^{0,4}$ (normalised)", ha="center", va="center", fontsize=6.9)
    cax = fig.add_axes([bx / W, 5.3 / H, bw / W, 1.5 / H])
    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap="jet")
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[0, .5, 1]); cb.ax.tick_params(labelsize=6.5, length=1.6, width=.35, pad=1.2); cb.outline.set_linewidth(.35)
    fig.savefig(f"{stem}.pdf", dpi=300); fig.savefig(f"{stem}.png", dpi=220); print("saved", f"{stem}.pdf", f"{stem}.png")


if __name__ == "__main__":
    main()
