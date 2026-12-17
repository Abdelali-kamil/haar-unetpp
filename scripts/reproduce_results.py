#!/usr/bin/env python3
"""Reproduce every table value and statistical result of the paper from the per-case results in results/.

Statistics (as in the paper):
  * single-method mean: 95% percentile bootstrap interval, 2,000 patient resamples (seed 42);
  * mean Dice differences: paired percentile bootstrap, 10,000 resamples (seed 0), two-sided Wilcoxon signed-rank test,
    Holm adjustment within each family; "significant" = interval excludes zero AND adjusted p < 0.05 (the two procedures
    assess different properties of the paired differences; intervals are not adjusted for multiple comparisons);
  * HD95*: undefined HD95 (one empty mask) replaced by 373.13 mm (diagonal of the 240x240x155 BraTS volume);
  * paired Hodges-Lehmann shift: median of Walsh averages, percentile bootstrap (10,000 resamples, seed 0).
Writes outputs/reproduced_results.json and prints the tables. No data other than results/ is needed.
Usage: python scripts/reproduce_results.py [--skip-hl]"""
import sys, json, argparse, pathlib
import numpy as np, pandas as pd, scipy.stats as st

ROOT = pathlib.Path(__file__).resolve().parents[1]; RES = ROOT / "results"
HD_PENALTY = 373.13
METHODS = ["nnunet", "henry_et_al", "nnformer", "segresnet", "swin_unetr", "transbts", "unetr", "unet3d"]
LABEL = {"nnunet": "nnU-Net", "henry_et_al": "Henry et al.", "nnformer": "nnFormer", "segresnet": "SegResNet", "swin_unetr": "Swin UNETR",
         "transbts": "TransBTS", "unetr": "UNETR", "unet3d": "3D U-Net", "haar_unetpp_single": "Haar U-Net++ (ours)",
         "nnunet_fivefold": "nnU-Net, five-fold", "haar_unetpp_fivefold": "Haar U-Net++, five-fold"}


def ci(a, n=10000, s=0):
    a = np.asarray(a, float)
    return np.percentile(a[np.random.default_rng(s).integers(len(a), size=(n, len(a)))].mean(1), [2.5, 97.5])


def compare(ours, others):
    """ours: (n,), others: (n, k). Paired bootstrap + Wilcoxon, Holm over the k comparisons."""
    d = np.asarray(ours, float)[:, None] - np.asarray(others, float)
    ps = np.array([st.wilcoxon(y).pvalue for y in d.T]); ii = ps.argsort()
    ph = np.minimum(1, np.maximum.accumulate(ps[ii] * np.arange(len(ii), 0, -1)))[ii.argsort()]
    out = []
    for j, y in enumerate(d.T):
        lo, hi = ci(y)
        out.append(dict(diff=float(y.mean()), lo=float(lo), hi=float(hi), p=float(ps[j]), p_holm=float(ph[j]),
                        ours_better_cases=int((y > 0).sum()), significant=bool(lo * hi > 0 and ph[j] < 0.05)))
    return out


def hodges_lehmann(diff, n_boot=10000, seed=0):
    p = np.triu_indices(len(diff)); hl = lambda x: float(np.median((x[p[0]] + x[p[1]]) * .5))
    rng = np.random.default_rng(seed); b = [hl(rng.choice(diff, len(diff))) for _ in range(n_boot)]
    return hl(diff), *np.percentile(b, [2.5, 97.5])


def load(folder, key):
    return pd.read_csv(RES / "per_case" / folder / f"{key}.csv", index_col="Patient_ID")


def table(folder, keys):
    ds = [load(folder, k) for k in keys]; ids = ds[0].index
    assert all(set(d.index) == set(ids) for d in ds); ds = [d.loc[ids] for d in ds]
    rows = []
    for k, d in zip(keys, ds):
        dc = d[["Dice_ET", "Dice_TC", "Dice_WT"]].values; h = np.nan_to_num(d[["HD95_ET", "HD95_TC", "HD95_WT"]].values, nan=HD_PENALTY)
        rows.append(dict(method=LABEL[k], Dice_ET=dc[:, 0].mean(), Dice_TC=dc[:, 1].mean(), Dice_WT=dc[:, 2].mean(), Dice_Mean=dc.mean(),
                         HD95_ET=h[:, 0].mean(), HD95_TC=h[:, 1].mean(), HD95_WT=h[:, 2].mean(), HD95_Mean=h.mean(),
                         undefined_hd95=int(np.isnan(d[["HD95_ET", "HD95_TC", "HD95_WT"]].values).sum())))
    return pd.DataFrame(rows).set_index("method"), ds


def marks(t):
    """Bold = best, underline = second best per column (Dice: higher, HD95*: lower)."""
    m = pd.DataFrame("", index=t.index, columns=t.columns[:8])
    for c in m.columns:
        order = t[c].rank(ascending=c.startswith("HD95"), method="min")
        m.loc[order == 1, c] = "best"; m.loc[order == 2, c] = "second"
    return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--skip-hl", action="store_true"); a = ap.parse_args()
    R = {}; pd.set_option("display.width", 200)
    singles = METHODS + ["haar_unetpp_single"]
    for folder, name in (("brats2021_test", "table2_brats2021"), ("ds007045", "table3_ds007045")):
        t, ds = table(folder, singles); x = np.stack([d.Dice_Mean.values for d in ds], 1)
        cmp = compare(x[:, 8], x[:, :8]); lo, hi = ci(x[:, 8], 2000, 42)
        print(f"\n=== {name}: single networks (n={len(x)}) ===\n" + t.round(4).to_string())
        print("best/second:\n" + marks(t).to_string())
        print("ours vs each method (dagger = significant):", {LABEL[k]: c["significant"] for k, c in zip(METHODS, cmp)})
        R[name] = dict(table=t.round(6).reset_index().to_dict("records"), marks=marks(t).reset_index().to_dict("records"),
                       ours_mean_ci_2000=[float(x[:, 8].mean()), float(lo), float(hi)],
                       comparisons={LABEL[k]: c for k, c in zip(METHODS, cmp)})
        if folder == "ds007045":
            nn = x[:, 8] - x[:, 0]; R[name]["ours_minus_nnunet_mean_ci"] = [float(nn.mean()), *map(float, ci(nn))]
            if not a.skip_hl: R[name]["ours_minus_nnunet_hodges_lehmann"] = list(map(float, hodges_lehmann(nn)))
            hd = t.loc[["Haar U-Net++ (ours)", "nnU-Net"]]
            R[name]["undefined_hd95"] = hd.undefined_hd95.to_dict()
            gap = hd.HD95_Mean.diff().iloc[-1] * -1; penalty = (hd.undefined_hd95.iloc[0] - hd.undefined_hd95.iloc[1]) * HD_PENALTY / (3 * len(x))
            R[name]["mean_hd95_gap_to_nnunet"] = float(gap); R[name]["net_penalty_contribution"] = float(penalty)
            # five-fold models
            t5, d5 = table(folder, ["nnunet_fivefold", "haar_unetpp_fivefold"]); x5 = np.stack([d.Dice_Mean.loc[ds[0].index].values for d in d5], 1)
            diff = x5[:, 1] - x5[:, 0]; p = float(st.wilcoxon(diff).pvalue)
            vs_single = compare(x5[:, 1], x[:, :8])
            print("\n=== five-fold models (ds007045) ===\n" + t5.round(4).to_string())
            R["table3_fivefold"] = dict(table=t5.round(6).reset_index().to_dict("records"), marks=marks(t5).reset_index().to_dict("records"),
                                        ours_minus_nnunet=[float(diff.mean()), *map(float, ci(diff))], wilcoxon_p=p,
                                        vs_single_networks={LABEL[k]: c for k, c in zip(METHODS, vs_single)})
            # representative cases for Fig. 5 (fixed rule)
            ids = ds[0].index; h = x[:, 8, None] - x[:, [1, 2]]; picks = {}
            for q in (.25, .5, .75):
                ix = np.abs(x[:, 8] - np.quantile(x[:, 8], q)).argsort()[:10]; z = h[ix] - np.median(h, 0)
                picks[str(q)] = ids[ix[np.abs(z).sum(1).argmin()]]
            R["fig5_cases"] = picks; print("Fig. 5 cases:", picks)
    # ---------------- ablation (Table 1, Fig. 3, sensitivity) ----------------
    emp = pd.read_csv(RES / "sensitivity/ds007045_reference_et_empty.csv", index_col=0).et_empty
    R["ablation"] = {}
    for ep, f in (("heldout_fold0", "heldout_fold0_mean_dice_per_case.csv"), ("ds007045", "ds007045_mean_dice_per_case.csv")):
        A = pd.read_csv(RES / "ablation" / f, index_col=0); u = A.values.reshape(len(A), 3, 6)   # variants: haar_dwt, maxpool, s2d
        assert [c.rsplit("_seed", 1)[0] for c in A.columns[::6]] == ["haar_dwt", "maxpool_projection", "space_to_depth"]
        assert [c.rsplit("_seed", 1)[1] for c in A.columns[:6]] == ["1", "2", "3", "4", "5", "42"]
        res = {}
        for n, sel in ((3, [0, 1, 5]), (6, list(range(6)))):
            v = u[:, :, sel].mean(0); x = u[:, :, sel].mean(2)
            res[f"{n}_runs"] = dict(variant_mean=v.mean(1).tolist(), variant_sd=v.std(1, ddof=1).tolist(), run_range=np.ptp(v, 1).tolist(),
                                    run_means=v.tolist(), contrasts=dict(zip(["dwt_minus_maxpool", "dwt_minus_s2d"], compare(x[:, 0], x[:, 1:]))))
            if ep == "ds007045":
                keep = ~emp.loc[A.index].values; res[f"{n}_runs"]["et_nonempty_subgroup"] = dict(zip(["dwt_minus_maxpool", "dwt_minus_s2d"], compare(x[keep, 0], x[keep, 1:])))
        x3 = u[:, :, [0, 1]].mean(2); res["3_runs_without_seed42"] = dict(zip(["dwt_minus_maxpool", "dwt_minus_s2d"], compare(x3[:, 0], x3[:, 1:])))
        R["ablation"][ep] = res
        print(f"\n=== ablation {ep}: 3-run means {np.round(res['3_runs']['variant_mean'], 4)} SD {np.round(res['3_runs']['variant_sd'], 4)}"
              f" | contrasts {[(k, round(c['diff'], 4), round(c['lo'], 4), round(c['hi'], 4), c['significant']) for k, c in res['3_runs']['contrasts'].items()]}")
    # ---------------- plain-inference sensitivity ----------------
    R["plain_inference"] = {}
    for folder in ("brats2021_test", "ds007045"):
        ids = load(folder, "haar_unetpp_single").index
        x = pd.read_csv(RES / f"sensitivity/plain_inference_single_{folder}.csv", index_col="Patient_ID").loc[ids].Dice_Mean.values
        four = ["swin_unetr", "segresnet", "unetr", "unet3d"]; o = np.stack([load(folder, k).loc[ids].Dice_Mean.values for k in four], 1)
        R["plain_inference"][folder] = dict(mean=float(x.mean()), comparisons={LABEL[k]: c for k, c in zip(four, compare(x, o))})
    out = ROOT / "outputs"; out.mkdir(exist_ok=True); (out / "reproduced_results.json").write_text(json.dumps(R, indent=1, default=float))
    print(f"\nwritten {out / 'reproduced_results.json'}")


if __name__ == "__main__":
    main()
