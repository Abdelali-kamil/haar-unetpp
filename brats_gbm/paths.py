"""Data and split locations. Override with environment variables; defaults are relative to the repository."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# BraTS 2021 training data: one folder per case, BraTS2021_xxxxx/BraTS2021_xxxxx_{t1,t1ce,t2,flair,seg}.nii.gz
BRATS_DIR = Path(os.environ.get("BRATS2021_DIR", REPO / "data" / "BraTS2021"))
# Staged OpenNeuro ds007045 cohort written by scripts/data/stage_ds007045.py (cases.csv + images in LPS orientation)
DS007045_DIR = Path(os.environ.get("DS007045_DIR", REPO / "data" / "ds007045_staged"))
# Fixed case lists (BraTS 2021 train/val/test, ablation split, ds007045 cases)
SPLITS_DIR = Path(os.environ.get("SPLITS_DIR", REPO / "splits"))
