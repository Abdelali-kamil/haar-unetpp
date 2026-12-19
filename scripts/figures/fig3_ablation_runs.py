"""Figure 4: run-level view of the downsampling ablation (three training runs per variant; open square = seed-42
Haar run, which was also used for recipe selection). Reads results/ablation/run_means.csv.
Usage: python scripts/figures/fig3_ablation_runs.py OUT.pdf"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Nimbus Sans", "Arial"], "font.size": 8,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#0b0b0b", "axes.labelcolor": "#0b0b0b"})
import pathlib, pandas as pd
_r = pd.read_csv(pathlib.Path(__file__).resolve().parents[2] / "results/ablation/run_means.csv")
_name = {"maxpool_projection": "Max-pool + projection", "space_to_depth": "Space-to-depth", "haar_dwt": "3D Haar DWT (ours)"}
RUNS = {_name[v]: {int(r.seed): (round(r.heldout, 4), round(r.ds007045, 4)) for r in _r[(_r.variant == v) & _r.seed.isin([42, 1, 2])].itertuples()}
        for v in ("maxpool_projection", "space_to_depth", "haar_dwt")}   # arm: {seed: (held-out 200, independent cohort 363)}
THREE_RUN_MEAN_SD = {"Max-pool + projection": ((0.9035, 0.0030), (0.9135, 0.0014)), "Space-to-depth": ((0.9014, 0.0010), (0.9114, 0.0038)),
          "3D Haar DWT (ours)": ((0.9019, 0.0016), (0.9121, 0.0011))}
for arm, runs in RUNS.items():  # the per-run values reproduce the three-run means and SDs of Sect. 4.5 (4 decimals)
    for j in range(2):
        v = np.array([r[j] for r in runs.values()])
        assert (round(v.mean(), 4), round(v.std(ddof=1), 4)) == THREE_RUN_MEAN_SD[arm][j], (arm, j, v.mean(), v.std(ddof=1))
COL = {"Max-pool + projection": "#e07b39", "Space-to-depth": "#2a9d8f", "3D Haar DWT (ours)": "#3f85ca"}
fig, axes = plt.subplots(1, 2, figsize=(122 / 25.4, 1.85), dpi=300)
for j, (ax, title) in enumerate(zip(axes, ("(a) Dataset A held-out subset (200)", "(b) Dataset B (363)"))):
    for i, (arm, runs) in enumerate(RUNS.items()):
        v = np.array([r[j] for r in runs.values()])
        ax.plot([v.min(), v.max()], [i, i], color=COL[arm], lw=1.2, alpha=0.45, solid_capstyle="round")
        for seed, r in runs.items():
            m0 = arm.startswith("3D") and seed == 42
            ax.plot(r[j], i, marker="s" if m0 else "o", ms=4.2, mfc="white" if m0 else COL[arm], mec=COL[arm], mew=1.0, zorder=4)
        ax.plot(v.mean(), i, marker="|", ms=11, mew=1.6, color="#0b0b0b", zorder=5)
        ax.text(1.02, i, f"{v.mean():.4f}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=7)
    ax.set_yticks(range(3), ["Max-pool +\nprojection", "Space-to-\ndepth", "3D Haar\nDWT (ours)"], fontsize=7.5); ax.set_ylim(-0.6, 2.6)
    [t.set_weight("bold") for t in ax.get_yticklabels() if t.get_text().startswith("3D")]
    ax.tick_params(axis="x", labelsize=7)
    ax.set_xlabel("Mean Dice of one run", fontsize=7.5); ax.set_title(title, fontsize=7.5, loc="left", weight="bold")
    ax.grid(axis="x", color="#e6e5e0", lw=0.5); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].set_xlim(0.8990, 0.9070); axes[1].set_xlim(0.9060, 0.9160)
axes[0].set_xticks([0.900, 0.902, 0.904, 0.906]); axes[1].set_xticks([0.907, 0.910, 0.913, 0.916])
axes[1].set_yticklabels([]); axes[1].tick_params(axis="y", length=0)
fig.subplots_adjust(left=0.155, right=0.885, wspace=0.34, bottom=0.24, top=0.87)
fig.savefig(sys.argv[1])
print("per-run values reproduce the three-run means and SDs of Sect. 4.5: True")
