#!/usr/bin/env python3
"""Stage OpenNeuro ds007045 for inference: bring every image and mask (derivatives/processing, derivatives/segmentation)
to the BraTS 2021 array orientation by header-determined axis flips only (no resampling; volumes stay 182x218x182 at 1 mm).
Labels are kept as stored (1 necrotic core, 2 oedema, 3 enhancing tumour). Writes <DS007045_DIR>/images/<case>/
<case>-{t1n,t1c,t2w,t2f,seg}.nii.gz, cases.csv, nnunet_in/ (inputs for nnU-Net) and stage_check.csv. Case name = subject id.
Inputs: $DS007045_RAW/ds007045/derivatives and one BraTS 2021 image ($BRATS2021_DIR) as the orientation reference."""
import os, sys, glob, numpy as np, nibabel as nib, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from nibabel.orientations import io_orientation, axcodes2ornt, ornt_transform
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from brats_gbm.paths import BRATS_DIR, DS007045_DIR  # noqa: E402
X = str(DS007045_DIR); ST = f"{X}/images"; os.makedirs(X, exist_ok=True)
D = os.path.join(os.environ.get("DS007045_RAW", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "ds007045_raw")), "ds007045", "derivatives")
REF = nib.load(str(BRATS_DIR / "BraTS2021_00000" / "BraTS2021_00000_flair.nii.gz"))
TGT = axcodes2ornt(nib.aff2axcodes(REF.affine))
SRC = {"t1n": "processing/{s}/{s}_t1_MNI152_brain.nii.gz", "t1c": "processing/{s}/{s}_t1ce_MNI152_brain.nii.gz",
       "t2w": "processing/{s}/{s}_t2_MNI152_brain.nii.gz", "t2f": "processing/{s}/{s}_flair_MNI152_brain.nii.gz",
       "seg": "segmentation/{s}/{s}_MNI152_tumor-mask.nii.gz"}

def stage(s):
    case = s; os.makedirs(f"{ST}/{case}", exist_ok=True)
    r = dict(case=case, subject=s, site=s[4:].rstrip("0123456789"), group="glioma")
    arrs = {}
    for k, pat in SRC.items():
        src = f"{D}/{pat.format(s=s)}"; img = nib.load(src)
        out = img.as_reoriented(ornt_transform(io_orientation(img.affine), TGT))
        assert "".join(nib.aff2axcodes(out.affine)) == "".join(nib.aff2axcodes(REF.affine)), (s, k)
        dst = f"{ST}/{case}/{case}-{k}.nii.gz"; nib.save(out, dst)
        r[k] = dst; r[f"{k}_orig"] = src; r[f"{k}_axcodes_orig"] = "".join(nib.aff2axcodes(img.affine))
        arrs[k] = np.asanyarray(out.dataobj)
    seg = arrs["seg"]; brain = arrs["t2f"] > 0
    r.update(shape="x".join(map(str, seg.shape)), labels=" ".join(map(str, np.unique(seg).astype(int))),
             wt_voxels=int((seg > 0).sum()), wt_inside_brain=round(float((brain & (seg > 0)).sum() / max((seg > 0).sum(), 1)), 4))
    return r

if __name__ == "__main__":
    subs = sorted(os.path.basename(d) for d in glob.glob(f"{D}/processing/sub-*")); assert len(subs) == 363
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", "2"))) as ex: rows = list(ex.map(stage, subs, chunksize=4))
    d = pd.DataFrame(rows); d.to_csv(f"{X}/cases.csv", index=False)
    nn = f"{X}/nnunet_in"; os.makedirs(nn, exist_ok=True)
    for r in d.itertuples():
        for j, k in enumerate(("t1n", "t1c", "t2w", "t2f")):
            dst = f"{nn}/{r.case}_{j:04d}.nii.gz"
            if not os.path.lexists(dst): os.symlink(getattr(r, k), dst)
    d[["case", "subject", "seg_axcodes_orig", "t2f_axcodes_orig", "shape", "labels", "wt_voxels", "wt_inside_brain"]].to_csv(f"{X}/stage_check.csv", index=False)
    print("staged", len(d), "| shapes", d["shape"].value_counts().to_dict(), "| original seg orientations", d.seg_axcodes_orig.value_counts().to_dict())
    print("WT inside brain: min", d.wt_inside_brain.min(), "| cases < 0.99:", d[d.wt_inside_brain < 0.99][["case", "wt_inside_brain"]].values.tolist())
    print("nnU-Net inputs:", len(os.listdir(nn)) // 4, "cases")
