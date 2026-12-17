"""Every table value, mark and significance annotation of the paper is reproduced from results/ (run on the CPU).
Run: pytest tests/test_reproduce_results.py   (takes a few minutes: bootstrap and Hodges-Lehmann resampling)"""
import json, pathlib, subprocess, sys
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXP = json.loads((ROOT / "tests/expected_manuscript_values.json").read_text())
NAMES = {"Haar U-Net++ (ours)": "Haar U-Net++ (ours)", "Haar U-Net++, five-fold": "Haar U-Net++, five-fold", "nnU-Net, five-fold": "nnU-Net, five-fold"}
COLS = ["Dice_ET", "Dice_TC", "Dice_WT", "Dice_Mean", "HD95_ET", "HD95_TC", "HD95_WT", "HD95_Mean"]


@pytest.fixture(scope="module")
def R():
    subprocess.run([sys.executable, str(ROOT / "scripts/reproduce_results.py")], check=True, capture_output=True)
    return json.loads((ROOT / "outputs/reproduced_results.json").read_text())


def fmt(v, j): return f"{v:.4f}" if j < 4 else f"{v:.2f}"
def ci(c): return f"{c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}]"


def check_table(rows, marks, expected, sig=None):
    for r, m in zip(rows, marks):
        e = expected[r["method"]]
        for j, c in enumerate(COLS):
            assert fmt(r[c], j) == e[j]["value"], (r["method"], c)
            assert m[c] == e[j]["mark"], (r["method"], c, m[c], e[j]["mark"])
        if sig is not None and r["method"] in sig:
            assert sig[r["method"]]["significant"] == e[3]["dagger"], r["method"]


def test_table2_brats2021(R):
    t = R["table2_brats2021"]; check_table(t["table"], t["marks"], EXP["table2_brats2021"], t["comparisons"])


def test_table3_single_and_fivefold(R):
    t = R["table3_ds007045"]; check_table(t["table"], t["marks"], EXP["table3_ds007045"], t["comparisons"])
    f = R["table3_fivefold"]; check_table(f["table"], [{k: ("best" if v == "best" else "") for k, v in m.items()} for m in f["marks"]], EXP["table3_ds007045"])
    assert ci(f["ours_minus_nnunet"]) == EXP["text"]["fivefold_ours_minus_nnunet"] and f"{f['wilcoxon_p']:.2f}" == EXP["text"]["fivefold_wilcoxon_p"]
    assert sorted(k for k, c in f["vs_single_networks"].items() if c["significant"]) == sorted(EXP["text"]["fivefold_significant_vs"])


def test_text_values(R):
    T = EXP["text"]; b = R["table2_brats2021"]["ours_mean_ci_2000"]; d = R["table3_ds007045"]
    assert f"{b[0]:.3f} [{b[1]:.3f}, {b[2]:.3f}]" == T["brats_ours_mean_ci"]
    x = d["ours_mean_ci_2000"]; assert f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]" == T["ds007045_ours_mean_ci"]
    assert ci(d["ours_minus_nnunet_mean_ci"]) == T["ds007045_ours_minus_nnunet"]
    assert ci(d["ours_minus_nnunet_hodges_lehmann"]) == T["ds007045_hodges_lehmann"]
    assert d["undefined_hd95"] == {"Haar U-Net++ (ours)": 14, "nnU-Net": 13}
    assert [f"{d['mean_hd95_gap_to_nnunet']:.2f}", f"{d['net_penalty_contribution']:.2f}"] == T["hd95_gap_and_penalty"]
    assert R["fig5_cases"] == T["fig5_cases"]
    assert {k: f"{v['mean']:.4f}" for k, v in R["plain_inference"].items()} == T["plain_inference_means"]


def test_ablation(R):
    E1 = EXP["table1"]; A = R["ablation"]
    for i, name in enumerate(["3D Haar DWT (ours)", "Max-pool + projection", "Space-to-depth"]):
        for ep, key in (("heldout_fold0", "heldout"), ("ds007045", "ds007045")):
            r = A[ep]["3_runs"]; assert [f"{r['variant_mean'][i]:.4f}", f"{r['variant_sd'][i]:.4f}"] == E1[name][key], (name, ep)
    for k, name in (("dwt_minus_maxpool", "DWT $-$ max-pool"), ("dwt_minus_s2d", "DWT $-$ space-to-depth")):
        got = [f"{v:+.4f}" for ep in ("heldout_fold0", "ds007045") for v in (A[ep]["3_runs"]["contrasts"][k][z] for z in ("diff", "lo", "hi"))]
        assert got == E1[name], (k, got)
        assert not A["heldout_fold0"]["3_runs"]["contrasts"][k]["significant"] and not A["ds007045"]["3_runs"]["contrasts"][k]["significant"]
    s42 = A["heldout_fold0"]["3_runs_without_seed42"]
    assert [f"{c['diff']:+.5f} [{c['lo']:+.5f}, {c['hi']:+.5f}]" for c in s42.values()] == EXP["text"]["seed42_excluded_heldout"]
    assert [f"{v:.4f}" for v in A["heldout_fold0"]["6_runs"]["variant_mean"]] == EXP["text"]["six_runs_heldout_means"]
    assert [f"{v:.4f}" for v in A["ds007045"]["6_runs"]["variant_mean"]] == EXP["text"]["six_runs_ds007045_means"]
    six = [ci([c["diff"], c["lo"], c["hi"]]) for ep in ("heldout_fold0", "ds007045") for c in A[ep]["6_runs"]["contrasts"].values()]
    assert six == EXP["text"]["six_runs_contrasts"] and not any(c["significant"] for ep in ("heldout_fold0", "ds007045") for c in A[ep]["6_runs"]["contrasts"].values())
    sub = A["ds007045"]["3_runs"]["et_nonempty_subgroup"]["dwt_minus_s2d"]
    assert f"{sub['diff']:+.4f} [{sub['lo']:+.5f}, {sub['hi']:+.4f}]" == EXP["text"]["et_nonempty_three_run_dwt_minus_s2d"] and sub["significant"]
    assert not A["ds007045"]["6_runs"]["et_nonempty_subgroup"]["dwt_minus_s2d"]["significant"]


def test_recipe_gain():
    d = json.loads((ROOT / "results/recipe_comparison_fold0.json").read_text())["gain_vs_batchnorm_adamw"]["henry_recipe_adopted"]
    assert f"{d['gain']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]" == EXP["text"]["recipe_gain"]
