"""Figure 3: per-case mean Dice of the nine single networks on (a) the Dataset A test set (BraTS 2021) and (b) Dataset B (ds007045).
Reads results/per_case. Usage: python scripts/figures/fig4_boxplots.py OUT.pdf"""
import sys
import os, json, pathlib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Nimbus Sans", "Arial"], "font.size": 8,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#0b0b0b", "axes.labelcolor": "#0b0b0b"})
BLUE, GREY, EDGE = "#2a78d6", "#d9d8d3", "#52514e"
I = pathlib.Path(__file__).resolve().parents[2] / 'results/per_case'
KEYS = ['nnunet','henry_et_al','nnformer','segresnet','swin_unetr','transbts','unetr','unet3d','haar_unetpp_single']
def panel(cohort):
    folder = {'ext': 'ds007045', 'test': 'brats2021_test'}[cohort]
    names=['nnU-Net','Henry et al.','nnFormer','SegResNet','Swin UNETR','TransBTS','UNETR','3D U-Net','Ours']
    return {k: pd.read_csv(I/folder/f'{key}.csv', index_col='Patient_ID', float_precision='round_trip').Dice_Mean for k, key in zip(names, KEYS)}
EXT, TEST=map(panel,['ext','test'])
for d, n in ((EXT, 363), (TEST, 125)):
    ids = next(iter(d.values())).index
    for k, v in d.items(): assert len(v) == n and set(v.index) == set(ids), (k, len(v))
LO = 0.60
def boxes(ax, d, title):
    names = sorted(d, key=lambda k: d[k].mean())
    for i, k in enumerate(names):
        v = d[k].values; col = BLUE if k.startswith("Ours") else GREY
        ax.boxplot(np.clip(v, LO, 1.0), positions=[i], vert=False, widths=0.62, patch_artist=True, whis=1.5,
                   medianprops=dict(color="#0b0b0b", lw=1), boxprops=dict(facecolor=col, edgecolor=EDGE, lw=0.6),
                   whiskerprops=dict(color=EDGE, lw=0.6), capprops=dict(color=EDGE, lw=0.6),
                   flierprops=dict(marker="o", ms=2, mfc="none", mec=EDGE, mew=0.4, alpha=0.7))
        ax.plot(v.mean(), i, marker="D", ms=3, mfc="white", mec="#0b0b0b", mew=0.6, zorder=5)
        ax.text(1.012, i, f"{v.mean():.3f}", va="center", ha="left", fontsize=7, color="#0b0b0b")
    ax.set_yticks(range(len(names)), names, fontsize=7)
    [t.set_weight("bold") for t in ax.get_yticklabels() if t.get_text().startswith("Ours")]
    ax.set_xlim(LO - 0.01, 1.14); ax.set_xticks([0.6, 0.8, 1.0], ["0.6", "0.8", "1.0"]); ax.tick_params(axis="x", labelsize=7); ax.spines["bottom"].set_bounds(LO - 0.01, 1.0); ax.set_xlabel("Per-case mean Dice", fontsize=7)
    ax.grid(axis="x", color="#e6e5e0", lw=0.5); ax.set_axisbelow(True); ax.set_title(title, fontsize=7.5, loc="left", x=-0.55, weight="bold")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
W = 122 / 25.4; fig = plt.figure(figsize=(W, 2.35), dpi=300)
pw, gap, left = 0.255, 0.225, 0.17
for j, (d, t) in enumerate(((TEST, "(a) Dataset A test set (125)"), (EXT, "(b) Dataset B (363)"))):
    boxes(fig.add_axes([left + j * (pw + gap), 0.18, pw, 0.72]), d, t)
fig.savefig(sys.argv[1])
print("means:", {t: {k: f"{v.mean():.3f}" for k, v in d.items()} for t, d in (("ext", EXT), ("test", TEST))})
print("clipped below 60:", {t: {k: int((v < LO).sum()) for k, v in d.items()} for t, d in (("ext", EXT), ("test", TEST))})
