"""Intensity normalisation and fixed-size windows for multi-channel 3D volumes.

Percentile clipping with min-max scaling and training on randomly placed fixed-size windows follow the
preprocessing of Henry et al. (BrainLes 2020, LNCS 12658).
"""
import random

import numpy as np


def irm_min_max_preprocess(image, low_perc=1, high_perc=99):
    """Clip a volume to the [low_perc, high_perc] percentiles of its positive voxels, then scale it to [0, 1].

    A volume without positive voxels is returned unchanged; a volume that is constant after clipping is returned
    clipped but not scaled.
    """
    positive = image[image > 0]
    if positive.size == 0:
        return image
    lo, hi = np.percentile(positive, [low_perc, high_perc])
    clipped = np.clip(image, lo, hi)
    vmin, vmax = clipped.min(), clipped.max()
    if vmax == vmin:
        return clipped
    return (clipped - vmin) / (vmax - vmin)


def zscore_normalise(img):
    """Standardise the non-zero voxels of `img` to zero mean and unit variance, in place; zero voxels stay 0."""
    inside = img != 0
    if inside.any():
        values = img[inside]
        img[inside] = (values - values.mean()) / values.std()
    return img


def _start(spare, training):
    """Offset of a window within `spare` surplus voxels: uniformly random when training, centred otherwise."""
    return random.randint(0, spare) if training else spare // 2


def pad_or_crop_image(image, seg=None, target_size=(128, 144, 144), training=True):
    """Bring the spatial size of `image` (C, Z, Y, X), and of `seg` if given, to `target_size`.

    Axes longer than the target are cropped to a window, shorter axes are zero-padded. Offsets are random when
    `training` and centred otherwise; the crop offsets of all axes are drawn before any padding offset.
    """
    spatial = image.shape[1:]
    window = [slice(None)]
    for n, t in zip(spatial, target_size):
        s = _start(n - t, training) if n > t else 0
        window.append(slice(s, s + min(n, t)))
    pads = [(0, 0)]
    for n, t in zip(spatial, target_size):
        before = _start(t - n, training) if n < t else 0
        pads.append((before, max(t - n, 0) - before))
    window = tuple(window)
    image = np.pad(image[window], pads)
    if seg is None:
        return image
    return image, np.pad(seg[window], pads)
