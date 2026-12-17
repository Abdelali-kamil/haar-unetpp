"""Batching of variable-size samples for the training DataLoader."""
import random

import torch
from torch.utils.data._utils.collate import default_collate

STRIDE = 16   # spatial sizes are rounded up to a multiple of the network's total downsampling factor


def custom_collate(batch):
    """Stack dict samples ('image', 'label' and metadata such as 'patient_id') into one batch.

    Each image and label is zero-padded to the largest spatial size in the batch, rounded up to a multiple of 16, at a
    random offset per axis. Samples that already have that size (such as 128^3 training windows) are unchanged.
    """
    size = [-(-max(s["label"].shape[d] for s in batch) // STRIDE) * STRIDE for d in (1, 2, 3)]
    first = batch[0]
    images = torch.zeros((len(batch), first["image"].shape[0], *size), dtype=first["image"].dtype)
    labels = torch.zeros((len(batch), first["label"].shape[0], *size), dtype=first["label"].dtype)
    meta = [{k: v for k, v in s.items() if k not in ("image", "label")} for s in batch]
    out = default_collate(meta) if meta[0] else {}
    for i, s in enumerate(batch):
        shape = s["image"].shape[1:]
        start = [random.randint(0, m - n) for m, n in zip(size, shape)]
        region = (i, slice(None)) + tuple(slice(a, a + n) for a, n in zip(start, shape))
        images[region] = s["image"]
        labels[region] = s["label"]
    out["image"] = images
    out["label"] = labels
    return out
