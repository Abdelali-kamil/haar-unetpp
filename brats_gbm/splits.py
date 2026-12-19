"""BraTS 2021 data splits. The study uses the fixed case lists in splits/ (checked against these functions by
scripts/train_brats.py): 1,000 training, 126 validation and 125 test cases (seed 42)."""
from __future__ import annotations

import glob
import os
import pathlib

import numpy as np
import pandas as pd

BRATS_TRAIN_FRAC = 0.8
# Fraction of the 251 held-out BraTS cases assigned to validation (126 cases); the
# remaining 125 cases form the test set. See `brats_split_3way`.
BRATS_VAL_FRAC_OF_HELDOUT = 0.5
SEED = 42


def brats_split(
    data_root: str,
    train_frac: float = BRATS_TRAIN_FRAC,
    seed: int = SEED,
) -> tuple[set[str], set[str]]:
    """Reproduce train.py's BraTS partition exactly.

    Returns (train_ids, heldout_ids): the 1,000 training cases and the 251
    held-out cases that `brats_split_3way` divides into validation and test.
    """
    import torch
    from torch.utils.data import random_split

    root = pathlib.Path(data_root)
    pats = sorted(d.name for d in root.glob("BraTS2021_*") if d.is_dir())
    n = len(pats)
    train_n = int(train_frac * n)
    tr, va = random_split(
        list(range(n)), [train_n, n - train_n],
        generator=torch.Generator().manual_seed(seed),
    )
    return {pats[i] for i in tr.indices}, {pats[i] for i in va.indices}


def brats_split_3way(
    data_root: str,
    train_frac: float = BRATS_TRAIN_FRAC,
    seed: int = SEED,
    val_frac_of_heldout: float = BRATS_VAL_FRAC_OF_HELDOUT,
) -> tuple[set[str], set[str], set[str]]:
    """Three-way BraTS 2021 partition: 1,000 training, 126 validation and 125 test cases (seed 42).

    The 251 cases held out by `brats_split` are divided into validation (post-processing selection, and checkpoint
    selection where a compared method's recipe requires it) and test. The test cases were not used for training;
    repeated evaluation during development may make results on them optimistic (see the paper's Limitations).
    """
    train_ids, heldout = brats_split(data_root, train_frac=train_frac, seed=seed)

    ordered = sorted(heldout)
    idx = np.random.default_rng(seed + 7).permutation(len(ordered))
    n_val = int(round(len(ordered) * val_frac_of_heldout))

    val = {ordered[i] for i in idx[:n_val]}
    test = {ordered[i] for i in idx[n_val:]}
    return train_ids, val, test


def freeze_brats_split(data_root: str, out_csv: str) -> pd.DataFrame:
    """Write the BraTS case->partition assignment so the split is auditable."""
    train, val, test = brats_split_3way(data_root)
    rows = (
        [{"case_id": c, "partition": "train"} for c in sorted(train)]
        + [{"case_id": c, "partition": "val"} for c in sorted(val)]
        + [{"case_id": c, "partition": "test"} for c in sorted(test)]
    )
    df = pd.DataFrame(rows)
    pathlib.Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def assert_disjoint(**partitions: list[str] | set[str]) -> None:
    """Raise if any two named partitions share a subject."""
    names = list(partitions)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = set(partitions[a]) & set(partitions[b])
            if overlap:
                raise AssertionError(
                    f"Leakage: {len(overlap)} subject(s) in both '{a}' and "
                    f"'{b}': {sorted(overlap)[:5]}"
                )
