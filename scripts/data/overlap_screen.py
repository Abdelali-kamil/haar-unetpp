#!/usr/bin/env python3
"""Patient-overlap screen of OpenNeuro ds007045 against all 1,251 BraTS 2021 cases. CPU only, no model.

Criteria: whole-tumour (WT) mask Dice at 2x
downsampling against every BraTS 2021 case, best match, FLAIR intensity correlation on that match;
flag = FLAIR corr > 0.8 or WT Dice > 0.9.
This cohort is in MNI152 space and BraTS 2021 in SRI24 (the BraTS grid), so the images are aligned first (gate only):
  1. Templates: mean within-brain z-scored T1 and mean brain mask of the 363 cohort subjects (MNI152 grid) and of every
     5th BraTS 2021 case (251 cases, BraTS grid). One affine MNI152 -> BraTS grid is estimated between the two templates
     (similarity on the brain masks, then affine on the T1 templates). Orientation is taken from the image headers.
  2. Every subject's mask (nearest neighbour) and FLAIR (linear) are resampled onto the BraTS grid with that transform.
  3. Gate A: the unchanged criteria on the template-aligned data.
  4. Gate B (sensitivity): the same patient processed by two pipelines can differ by an individual affine (BraTS: rigid to
     SRI24; this cohort: registration to MNI152). Candidates per subject: the 3 best BraTS cases by Gate-A WT Dice plus the
     3 best by low-resolution FLAIR similarity (3x3x3 block mean, within-brain z-score, cosine; independent of the masks,
     which a duplicate would have drawn separately). Each candidate is registered pairwise (affine, FLAIR, correlation
     metric) and WT Dice and FLAIR correlation are recomputed; same thresholds.
  A subject is flagged if Gate A or Gate B flags it. More than 5 % flagged (> 18 of 363): the cohort is not used.
  5. Positive controls: 20 BraTS 2021 cases (every 62nd) mapped into the MNI152 grid with the inverse template transform
     composed with a random affine perturbation (seed 0; scale 0.92-1.08 per axis, rotation +-5 deg, shift +-5 mm), then
     processed exactly like a cohort subject. Detected = flagged with its own source case as the flagging match.
     Negative controls: the same 20, with their source case removed from the candidate lists (different patients only);
     any flag there is a false positive.
Environment: GATE_WORKERS (default 4) processes, one thread each; GATE_ONLY_CONTROLS=1 runs steps 1, 2, 5 and the gates on
the controls only (method check; no cohort subject is gated). Outputs in $DS007045_DIR/overlap_screen/.
"""
import os, glob, json, time
import numpy as np, nibabel as nib, pandas as pd, SimpleITK as sitk
from concurrent.futures import ProcessPoolExecutor

sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
import sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from brats_gbm.paths import BRATS_DIR, DS007045_DIR  # noqa: E402
D = os.path.join(os.environ.get("DS007045_RAW", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "ds007045_raw")), "ds007045", "derivatives")
B = str(BRATS_DIR)
W = f"{DS007045_DIR}/overlap_screen"; AL = f"{W}/aligned"; CT = f"{W}/controls"; TF = f"{W}/mni152_to_brats_grid.tfm"
NW = int(os.environ.get("GATE_WORKERS", "4")); ONLY_CTL = os.environ.get("GATE_ONLY_CONTROLS") == "1"
SUBS = sorted(os.path.basename(d) for d in glob.glob(f"{D}/processing/sub-*"))
BC = sorted(os.path.basename(d) for d in glob.glob(f"{B}/BraTS2021_*"))
def ext(s, m): return f"{D}/processing/{s}/{s}_{m}_MNI152_brain.nii.gz"
def extseg(s): return f"{D}/segmentation/{s}/{s}_MNI152_tumor-mask.nii.gz"
def bra(c, m): return f"{B}/{c}/{c}_{m}.nii.gz"
REF = sitk.ReadImage(bra(BC[0], "flair"), sitk.sitkFloat32)      # BraTS grid, 240x240x155, 1 mm
EXTREF = sitk.ReadImage(ext(SUBS[0], "t1"), sitk.sitkFloat32)    # MNI152 grid, 182x218x182, 1 mm
os.makedirs(AL, exist_ok=True); os.makedirs(CT, exist_ok=True)

def P(*a):
    s = time.strftime("%F %T ") + " ".join(str(x) for x in a); print(s, flush=True)
    with open(f"{W}/gate_60.log", "a") as f: f.write(s + "\n")

def geom(path):
    r = sitk.ImageFileReader(); r.SetFileName(path); r.ReadImageInformation()
    return (r.GetSize(), tuple(round(v, 4) for v in r.GetSpacing()), tuple(round(v, 3) for v in r.GetOrigin()),
            tuple(round(v, 4) for v in r.GetDirection()))

def zbrain(path):
    a = sitk.GetArrayFromImage(sitk.ReadImage(path, sitk.sitkFloat32)); m = a > 0
    z = np.zeros(a.shape, np.float32); v = a[m]; z[m] = (v - v.mean()) / (v.std() + 1e-6)
    return z, m.astype(np.float32)

def mean_template(paths, refimg):
    sz = sm = None; n = 0
    with ProcessPoolExecutor(NW) as ex:
        for z, m in ex.map(zbrain, paths, chunksize=4):
            if sz is None: sz, sm = np.zeros_like(z), np.zeros_like(m)
            sz += z; sm += m; n += 1
    t = sitk.GetImageFromArray(sz / n); t.CopyInformation(refimg)
    pm = sitk.GetImageFromArray(sm / n); pm.CopyInformation(refimg)
    return t, pm

def dice_prob(a, b):
    a, b = a > 0.5, b > 0.5; return float(2 * (a & b).sum() / (a.sum() + b.sum() + 1e-9))

def reg(fixed, moving, tx, metric, iters, shrink=(4, 2, 1), sigma=(2, 1, 0), pct=0.25, fmask=None):
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMeanSquares() if metric == "ms" else R.SetMetricAsCorrelation()
    if fmask is not None: R.SetMetricFixedMask(fmask)
    R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(pct, 42)
    R.SetInterpolator(sitk.sitkLinear)
    R.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4, numberOfIterations=iters, relaxationFactor=0.5)
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetShrinkFactorsPerLevel(list(shrink)); R.SetSmoothingSigmasPerLevel(list(sigma)); R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    R.SetInitialTransform(tx, inPlace=True); R.Execute(fixed, moving)
    return round(R.GetMetricValue(), 5), R.GetOptimizerStopConditionDescription()[:80]

def template_transform():
    if os.path.exists(TF):
        P("template transform exists, reused:", TF); return read_tf()
    P("templates: BraTS 2021 every 5th case (", len(BC[::5]), ") and all", len(SUBS), "cohort subjects (T1)")
    Ft, Fm = mean_template([bra(c, "t1") for c in BC[::5]], REF)
    Mt, Mm = mean_template([ext(s, "t1") for s in SUBS], EXTREF)
    for nm, im in (("brats_t1z", Ft), ("brats_brainprob", Fm), ("mni_t1z", Mt), ("mni_brainprob", Mm)):
        sitk.WriteImage(im, f"{W}/template_{nm}.nii.gz")
    def q(tx):
        wm = sitk.GetArrayFromImage(sitk.Resample(Mm, Fm, tx, sitk.sitkLinear, 0.0)); fm = sitk.GetArrayFromImage(Fm)
        wt = sitk.GetArrayFromImage(sitk.Resample(Mt, Ft, tx, sitk.sitkLinear, 0.0)); ft = sitk.GetArrayFromImage(Ft)
        k = fm > 0.5; return dict(brain_dice=round(dice_prob(wm, fm), 4), t1_corr=round(float(np.corrcoef(wt[k], ft[k])[0, 1]), 4))
    sim = sitk.CenteredTransformInitializer(Fm, Mm, sitk.Similarity3DTransform(),
                                            sitk.CenteredTransformInitializerFilter.MOMENTS).Downcast()
    P("QC after moments initialisation:", q(sim))
    P("stage 1 similarity (brain masks, mean squares):", reg(Fm, Mm, sim, "ms", 300), q(sim))
    aff = sitk.AffineTransform(3); aff.SetCenter(sim.GetCenter()); aff.SetMatrix(sim.GetMatrix()); aff.SetTranslation(sim.GetTranslation())
    P("stage 2 affine (T1 templates, correlation):", reg(Ft, Mt, aff, "corr", 300), q(aff))
    P("affine matrix (row-major):", [round(v, 4) for v in aff.GetMatrix()], "translation:", [round(v, 2) for v in aff.GetTranslation()])
    sitk.WriteTransform(aff, TF); return aff

def read_tf():
    t = sitk.ReadTransform(TF).Downcast()
    if isinstance(t, sitk.CompositeTransform): t = t.GetNthTransform(0).Downcast()
    assert isinstance(t, sitk.AffineTransform), type(t)
    return t

_BRAIN = None
def align(job):
    global _BRAIN
    name, seg_path, flair_path = job
    T = read_tf()
    seg = sitk.ReadImage(seg_path); fl = sitk.ReadImage(flair_path, sitk.sitkFloat32)
    sa = sitk.Resample(seg, REF, T, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
    fa = sitk.Resample(fl, REF, T, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    sitk.WriteImage(sa, f"{AL}/{name}_seg.nii.gz"); sitk.WriteImage(fa, f"{AL}/{name}_flair.nii.gz")
    if _BRAIN is None: _BRAIN = sitk.GetArrayFromImage(sitk.ReadImage(f"{W}/template_brats_brainprob.nii.gz")) > 0.5
    fm = sitk.GetArrayFromImage(fa) > 0
    return dict(subject=name, wt_vox_source=int((sitk.GetArrayFromImage(seg) > 0).sum()),
                wt_vox_aligned=int((sitk.GetArrayFromImage(sa) > 0).sum()),
                brain_dice_vs_template=round(float(2 * (fm & _BRAIN).sum() / (fm.sum() + _BRAIN.sum())), 4))

def make_control(job):
    c, scales, angles, shift = job
    Tinv = read_tf().GetInverse()
    e = sitk.Euler3DTransform(); e.SetRotation(*[float(a) for a in angles])
    M = np.array(e.GetMatrix()).reshape(3, 3) @ np.diag(scales)
    Pt = sitk.AffineTransform(3)
    Pt.SetCenter(EXTREF.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in EXTREF.GetSize()]))
    Pt.SetMatrix([float(v) for v in M.ravel()]); Pt.SetTranslation([float(v) for v in shift])
    comp = sitk.CompositeTransform([Tinv, Pt])   # output MNI point -> perturbed -> BraTS point
    seg = sitk.ReadImage(bra(c, "seg")); fl = sitk.ReadImage(bra(c, "flair"), sitk.sitkFloat32)
    sitk.WriteImage(sitk.Resample(seg, EXTREF, comp, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8), f"{CT}/ctl_{c}_seg.nii.gz")
    sitk.WriteImage(sitk.Resample(fl, EXTREF, comp, sitk.sitkLinear, 0.0, sitk.sitkFloat32), f"{CT}/ctl_{c}_flair.nii.gz")
    return c

def zlow(path):
    a = np.asarray(nib.load(path).dataobj, np.float32)[:240, :240, :153].reshape(80, 3, 80, 3, 51, 3).mean((1, 3, 5))
    m = a > 0; z = np.zeros_like(a); v = a[m]; z[m] = (v - v.mean()) / (v.std() + 1e-6)
    z = z.ravel(); return z / (np.linalg.norm(z) + 1e-9)

def wtv(path): return (np.asarray(nib.load(path).dataobj)[::2, ::2, ::2] > 0).ravel()

def corr(job):
    name, c = job
    x = np.asarray(nib.load(f"{AL}/{name}_flair.nii.gz").dataobj, float); y = np.asarray(nib.load(bra(c, "flair")).dataobj, float)
    m = (x > 0) & (y > 0); return float(np.corrcoef(x[m], y[m])[0, 1]) if m.sum() > 100 else 0.0

def refine(job):
    key, name, cands = job
    mov = sitk.ReadImage(f"{AL}/{name}_flair.nii.gz", sitk.sitkFloat32); mseg = sitk.ReadImage(f"{AL}/{name}_seg.nii.gz")
    out = []
    for c in cands:
        fix = sitk.ReadImage(bra(c, "flair"), sitk.sitkFloat32)
        fseg = sitk.GetArrayFromImage(sitk.ReadImage(bra(c, "seg")))[::2, ::2, ::2] > 0
        tx = sitk.AffineTransform(3); tx.SetCenter(fix.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in fix.GetSize()]))
        try: reg(fix, mov, tx, "corr", 200, shrink=(4, 2), sigma=(2, 1), pct=0.1, fmask=sitk.Cast(fix > 0, sitk.sitkUInt8))
        except RuntimeError as err: out.append((c, float("nan"), float("nan"))); continue
        x = sitk.GetArrayFromImage(sitk.Resample(mov, fix, tx, sitk.sitkLinear, 0.0)); y = sitk.GetArrayFromImage(fix)
        m = (x > 0) & (y > 0); cr = float(np.corrcoef(x[m], y[m])[0, 1]) if m.sum() > 100 else 0.0
        a = sitk.GetArrayFromImage(sitk.Resample(mseg, fix, tx, sitk.sitkNearestNeighbor, 0))[::2, ::2, ::2] > 0
        out.append((c, float(2 * (a & fseg).sum() / (a.sum() + fseg.sum() + 1e-9)), cr))
    return key, out

def main():
    P(f"=== overlap screen start: workers {NW}, cohort subjects {len(SUBS)}, BraTS 2021 cases {len(BC)}, only controls {ONLY_CTL} ===")
    assert len(SUBS) == 363 and len(BC) == 1251
    with ProcessPoolExecutor(NW) as ex:
        gb = list(ex.map(geom, [bra(c, m) for c in BC for m in ("seg", "flair")], chunksize=50))
        ge = list(ex.map(geom, [ext(s, m) for s in SUBS for m in ("t1", "flair")], chunksize=50))
    nb = sum(g != geom(bra(BC[0], "flair")) for g in gb); ne = sum(g != geom(ext(SUBS[0], "t1")) for g in ge)
    P("geometry: BraTS seg/flair off the BraTS grid:", nb, "| cohort t1/flair off the MNI152 grid:", ne); assert nb == 0 and ne == 0
    template_transform()
    rng = np.random.default_rng(0); ctl = BC[::62][:20]
    cjobs = [(c, rng.uniform(0.92, 1.08, 3), np.deg2rad(rng.uniform(-5, 5, 3)), rng.uniform(-5, 5, 3)) for c in ctl]
    with ProcessPoolExecutor(NW) as ex: list(ex.map(make_control, cjobs))
    pd.DataFrame([dict(source=c, scale=np.round(s, 3).tolist(), rot_deg=np.round(np.rad2deg(a), 2).tolist(), shift_mm=np.round(t, 2).tolist())
                  for c, s, a, t in cjobs]).to_csv(f"{W}/controls_perturbation.csv", index=False)
    cn = [f"ctl_{c}" for c in ctl]
    ajobs = [(f"ctl_{c}", f"{CT}/ctl_{c}_seg.nii.gz", f"{CT}/ctl_{c}_flair.nii.gz") for c in ctl]
    if not ONLY_CTL: ajobs = [(s, extseg(s), ext(s, "flair")) for s in SUBS] + ajobs
    names = [j[0] for j in ajobs]
    with ProcessPoolExecutor(NW) as ex: qc = pd.DataFrame(list(ex.map(align, ajobs, chunksize=4)))
    P("aligned", len(qc), "| brain Dice vs BraTS template: min", qc.brain_dice_vs_template.min(), "p5",
      round(qc.brain_dice_vs_template.quantile(0.05), 4), "median", round(qc.brain_dice_vs_template.median(), 4),
      "| WT volume ratio aligned/source median", round(float((qc.wt_vox_aligned / qc.wt_vox_source.clip(lower=1)).median()), 3))
    with ProcessPoolExecutor(NW) as ex:
        Bv = np.stack(list(ex.map(wtv, [bra(c, "seg") for c in BC], chunksize=20)))
        Av = np.stack(list(ex.map(wtv, [f"{AL}/{n}_seg.nii.gz" for n in names], chunksize=8)))
    Bf = Bv.astype(np.float32); del Bv; bs = Bf.sum(1)
    d = np.empty((len(Av), len(BC)), np.float32)
    for i in range(0, len(Av), 32):
        a = Av[i:i + 32].astype(np.float32); d[i:i + 32] = 2 * (a @ Bf.T) / (a.sum(1)[:, None] + bs[None, :] + 1e-9)
    del Bf
    j = d.argmax(1)
    with ProcessPoolExecutor(NW) as ex:
        cr = list(ex.map(corr, [(n, BC[k]) for n, k in zip(names, j)], chunksize=4))
        Bz = np.stack(list(ex.map(zlow, [bra(c, "flair") for c in BC], chunksize=20)))
        Az = np.stack(list(ex.map(zlow, [f"{AL}/{n}_flair.nii.gz" for n in names], chunksize=8)))
    S = Az @ Bz.T; del Bz
    def cands(i, excl=-1):
        od = [k for k in np.argsort(-d[i]) if k != excl][:3]; of = [k for k in np.argsort(-S[i]) if k != excl][:3]
        return [BC[k] for k in dict.fromkeys(od + of)]
    rjobs = [(n, n, cands(i)) for i, n in enumerate(names)]
    rjobs += [(n + "#neg", n, cands(i, BC.index(n[4:]))) for i, n in enumerate(names) if n.startswith("ctl_")]
    P("gate A done; gate B (pairwise affine on Dice top 3 + FLAIR top 3) starting:", len(rjobs), "jobs,",
      sum(len(x[2]) for x in rjobs), "registrations")
    with ProcessPoolExecutor(NW) as ex: rb = dict(ex.map(refine, rjobs, chunksize=1))
    neg = {}
    for k, o in rb.items():
        if k.endswith("#neg"):
            okc = [x for x in o if x[1] == x[1]]
            neg[k[:-4]] = dict(NEG_max_dice=round(max([x[1] for x in okc], default=float("nan")), 4),
                               NEG_max_corr=round(max([x[2] for x in okc], default=float("nan")), 4),
                               NEG_false_positive=any(x[1] > 0.9 or x[2] > 0.8 for x in okc))
    rows = []
    for i, n in enumerate(names):
        o = rb[n]; okc = [x for x in o if x[1] == x[1]]
        bd = max(okc, key=lambda x: x[1]) if okc else (None, float("nan"), float("nan"))
        bc_ = max(okc, key=lambda x: x[2]) if okc else (None, float("nan"), float("nan"))
        fb = [x[0] for x in okc if x[1] > 0.9 or x[2] > 0.8]
        fa = bool(cr[i] > 0.8 or d[i, j[i]] > 0.9)
        rows.append(dict(subject=n, site=n[4:].rstrip("0123456789") if n.startswith("sub-") else "control",
                         A_best_brats21=BC[j[i]], A_wt_dice=round(float(d[i, j[i]]), 4), A_flair_corr=round(cr[i], 4), A_flag=fa,
                         B_candidates=";".join(c for c, _, _ in o), B_max_dice=round(bd[1], 4), B_max_dice_case=bd[0],
                         B_max_corr=round(bc_[2], 4), B_max_corr_case=bc_[0], B_flag=bool(fb), B_flag_cases=";".join(fb),
                         n_registration_failures=len(o) - len(okc), overlap_flag=fa or bool(fb)))
    res = pd.DataFrame(rows).merge(qc, on="subject")
    ctl_res = res[res.subject.str.startswith("ctl_")].copy(); coh = res[res.subject.str.startswith("sub-")].copy()
    ctl_res["source"] = ctl_res.subject.str[4:]
    ctl_res["detected_A"] = ctl_res.A_flag & (ctl_res.A_best_brats21 == ctl_res.source)
    ctl_res["detected_B"] = [s in f.split(";") for s, f in zip(ctl_res.source, ctl_res.B_flag_cases)]
    ctl_res["detected"] = ctl_res.detected_A | ctl_res.detected_B
    for c in ("NEG_max_dice", "NEG_max_corr", "NEG_false_positive"): ctl_res[c] = [neg[n][c] for n in ctl_res.subject]
    ctl_res.to_csv(f"{W}/gate_60_controls.csv", index=False)
    P("positive controls detected:", int(ctl_res.detected.sum()), "of", len(ctl_res), "| by gate A", int(ctl_res.detected_A.sum()),
      "| by gate B", int(ctl_res.detected_B.sum()), "| source = A best match", int((ctl_res.A_best_brats21 == ctl_res.source).sum()))
    P("controls A dice/corr median", round(ctl_res.A_wt_dice.median(), 3), round(ctl_res.A_flair_corr.median(), 3),
      "| B max dice/corr median", round(ctl_res.B_max_dice.median(), 3), round(ctl_res.B_max_corr.median(), 3))
    P("negative controls (source removed): false positives", int(ctl_res.NEG_false_positive.sum()), "of", len(ctl_res),
      "| max dice / corr: median", round(ctl_res.NEG_max_dice.median(), 3), round(ctl_res.NEG_max_corr.median(), 3),
      "max", round(ctl_res.NEG_max_dice.max(), 3), round(ctl_res.NEG_max_corr.max(), 3))
    summ = dict(controls_detected=int(ctl_res.detected.sum()), controls=len(ctl_res), only_controls=ONLY_CTL,
                negative_controls_false_positive=int(ctl_res.NEG_false_positive.sum()))
    if not ONLY_CTL:
        coh.to_csv(f"{W}/gate_60_results.csv", index=False)
        nf = int(coh.overlap_flag.sum())
        summ.update(cohort=len(coh), flagged=nf, flagged_A=int(coh.A_flag.sum()), flagged_B=int(coh.B_flag.sum()),
                    limit_5pct=int(np.floor(0.05 * len(coh))), cohort_usable=bool(nf <= 0.05 * len(coh)),
                    flagged_subjects=coh[coh.overlap_flag].subject.tolist())
        P("cohort: flagged", nf, "of", len(coh), "(A", summ["flagged_A"], "| B", summ["flagged_B"], ") | usable (<= 5 %):", summ["cohort_usable"])
        P("cohort A dice / corr: median", round(coh.A_wt_dice.median(), 3), round(coh.A_flair_corr.median(), 3), "max",
          round(coh.A_wt_dice.max(), 3), round(coh.A_flair_corr.max(), 3), "| B max dice / corr: median",
          round(coh.B_max_dice.median(), 3), round(coh.B_max_corr.median(), 3), "max", round(coh.B_max_dice.max(), 3), round(coh.B_max_corr.max(), 3))
        for _, r in coh[coh.overlap_flag].iterrows():
            P("FLAGGED", r.subject, "A:", r.A_best_brats21, r.A_wt_dice, r.A_flair_corr, "| B:", r.B_flag_cases, r.B_max_dice, r.B_max_corr)
    json.dump(summ, open(f"{W}/gate_60_summary{'_controls_only' if ONLY_CTL else ''}.json", "w"), indent=1)
    P("=== overlap screen end ===")

if __name__ == "__main__":
    main()
