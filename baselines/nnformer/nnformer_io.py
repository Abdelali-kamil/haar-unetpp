"""nnFormer input/output helpers.
  link_inputs <out_dir> <ids file> <case root> [flair_t1_t1ce_t2 names]  -> <case>_0000..0003 symlinks (authors' channel order)
  to_brats <pred_dir> <out_dir>            -> authors' labels (1 ED, 2 NCR, 3 ET) to BraTS 1 NCR / 2 ED / 4 ET, same geometry
"""
import os, sys, json, numpy as np, nibabel as nib
CH = ("flair", "t1", "t1ce", "t2")
def link_inputs(out, ids, root):
    os.makedirs(out, exist_ok=True); root = os.path.abspath(root)  # absolute symlink targets
    for c in [l.strip() for l in open(ids) if l.strip()]:
        for i, m in enumerate(CH):
            d = f"{out}/{c}_{i:04d}.nii.gz"
            if not os.path.lexists(d): os.symlink(f"{root}/{c}/{c}_{m}.nii.gz", d)
def to_brats(src, dst):
    os.makedirs(dst, exist_ok=True)
    for f in sorted(os.listdir(src)):
        if not f.endswith(".nii.gz"): continue
        g = nib.load(f"{src}/{f}"); s = np.asarray(g.dataobj).astype(np.uint8); o = np.zeros_like(s)
        o[s == 1] = 2; o[s == 2] = 1; o[s == 3] = 4
        nib.save(nib.Nifti1Image(o, g.affine, g.header), f"{dst}/{f}")
if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "link_inputs": link_inputs(*sys.argv[2:5])
    elif cmd == "to_brats": to_brats(*sys.argv[2:4])
