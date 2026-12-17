"""BraTS 2021 training and validation datasets.

Each case folder holds BraTS2021_xxxxx_{t1,t1ce,t2,flair,seg}.nii.gz. A sample is the four modalities in the order
(t1, t1ce, t2, flair), each normalised on its own, with the nested regions (ET, TC, WT) of the reference labels, both
cropped or padded to 128^3. The preprocessing follows Henry et al. (BrainLes 2020, LNCS 12658).
"""
import pathlib
import random

import numpy as np
import SimpleITK as sitk
import torch
from torch.utils.data import Dataset

from brats_gbm.data.image import irm_min_max_preprocess, pad_or_crop_image, zscore_normalise
from brats_gbm.paths import BRATS_DIR

MODALITIES = ("t1", "t1ce", "t2", "flair")
PATCH = (128, 128, 128)


def _case_files(case_dir, with_seg):
    """Map each modality (and 'seg') to its NIfTI file in `case_dir`; None if any is missing."""
    files = {}
    for key in MODALITIES + (("seg",) if with_seg else ()):
        hits = sorted(case_dir.glob(f"*_{key}.nii*"))
        if not hits:
            return None
        files[key] = hits[0]
    return files


def _regions(seg):
    """BraTS labels (1 necrotic core, 2 oedema, 4 enhancing) to ET, TC = ET + core, WT = TC + oedema."""
    et = seg == 4
    tc = et | (seg == 1)
    wt = tc | (seg == 2)
    return np.stack([et, tc, wt])


class Brats(Dataset):
    """Cases in `patients_dir` (folders named by case id); folders missing a file are skipped.

    `training=True` takes a randomly placed 128^3 window and, with `data_aug`, applies `augment`; `training=False`
    takes the centred window without augmentation. `datas` lists the cases as dicts with 'id' and the file paths.
    """

    def __init__(self, patients_dir, training=True, data_aug=False, no_seg=False, normalisation="minmax",
                 aug_mode="standard"):
        super().__init__()
        if aug_mode != "standard":
            raise ValueError("only aug_mode='standard', the augmentation used in the paper, is included")
        self.training = training
        self.data_aug = data_aug
        self.no_seg = no_seg
        self.normalise = irm_min_max_preprocess if normalisation == "minmax" else zscore_normalise
        self.datas = []
        for case_dir in map(pathlib.Path, patients_dir):
            files = _case_files(case_dir, with_seg=not no_seg)
            if files is not None:
                self.datas.append({"id": case_dir.name, "seg": None, **files})
        print(f"Brats: {len(self.datas)} of {len(patients_dir)} case folders complete")

    def __len__(self):
        return len(self.datas)

    def __getitem__(self, idx):
        case = self.datas[idx]
        image = np.stack([self.normalise(self.load_nii(case[m])) for m in MODALITIES])
        if self.no_seg:
            label = np.zeros((3, *image.shape[1:]))
        else:
            label = _regions(self.load_nii(case["seg"]))
        image, label = pad_or_crop_image(image, label, target_size=PATCH, training=self.training)
        if self.training and self.data_aug:
            image, label = self.augment(image, label)
        return {
            "patient_id": case["id"],
            "image": torch.from_numpy(image.astype("float32")),
            "label": torch.from_numpy(label.astype("float32")),
        }

    def augment(self, img, lbl):
        """Spatial and intensity augmentation of a training window.

        Spatial transforms (flips on all three axes, in-plane rotations by multiples of 90 degrees) need no
        interpolation and are applied to image and label together. Intensity transforms act on the image only,
        per channel, because the four modalities are normalised independently.
        """
        # Spatial: image and label together.
        for axis in (1, 2, 3):  # z, y, x; axis 0 is channel/region
            if random.random() < 0.5:
                img = np.flip(img, axis=axis)
                lbl = np.flip(lbl, axis=axis)
        k = random.randint(0, 3)
        if k:
            img = np.rot90(img, k=k, axes=(2, 3))
            lbl = np.rot90(lbl, k=k, axes=(2, 3))

        # flip/rot90 return views; the intensity transforms below write in place, so take contiguous copies.
        img = np.ascontiguousarray(img, dtype=np.float32)
        lbl = np.ascontiguousarray(lbl)

        # Intensity: image only, independently per modality.
        for c in range(img.shape[0]):
            if random.random() < 0.5:
                img[c] = img[c] * random.uniform(0.9, 1.1) + random.uniform(-0.1, 0.1)
            if random.random() < 0.3:
                lo, hi = float(img[c].min()), float(img[c].max())
                if hi > lo:
                    scaled = (img[c] - lo) / (hi - lo)
                    img[c] = scaled ** random.uniform(0.7, 1.5) * (hi - lo) + lo
            if random.random() < 0.2:
                img[c] = img[c] + np.random.normal(0.0, 0.02, img[c].shape)
        return img, lbl

    @staticmethod
    def load_nii(path):
        return sitk.GetArrayFromImage(sitk.ReadImage(str(path)))


def get_brats_train_val(data_root=None, seed=42, data_aug=True, normalisation="minmax", aug_mode="standard"):
    """Training and validation datasets of the fixed three-way split (1,000 / 126 / 125 cases).

    The training dataset uses random windows and, with `data_aug`, augmentation; the validation dataset uses the
    centred window without augmentation. Returns ``(train_dataset, val_dataset, test_ids)``: the test cases are
    returned as ids only, so nothing in training can load them.
    """
    from brats_gbm.splits import assert_disjoint, brats_split_3way

    root = pathlib.Path(data_root or BRATS_DIR).resolve()
    train_ids, val_ids, test_ids = brats_split_3way(str(root), seed=seed)
    assert_disjoint(train=train_ids, val=val_ids, test=test_ids)

    def dirs(ids):
        return sorted((root / i for i in ids), key=lambda p: p.name)

    train_dataset = Brats(
        dirs(train_ids), training=True, data_aug=data_aug, normalisation=normalisation, aug_mode=aug_mode)
    val_dataset = Brats(
        dirs(val_ids), training=False, data_aug=False, normalisation=normalisation)
    return train_dataset, val_dataset, sorted(test_ids)
