from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

CLASSES = ["any", "epidural", "intraparenchymal", "intraventricular", "subarachnoid", "subdural"]
WINDOWS = [(40, 80), (80, 200), (40, 380)]  # (level, width): brain, blood, soft tissue
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)  # ImageNet stats
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_labels(csv_path):
    """One row per (image, subtype) -> one row per image with 6 columns."""
    df = pd.read_csv(csv_path)
    df[["image", "subtype"]] = df["ID"].str.rsplit("_", n=1, expand=True)
    df = df.drop_duplicates(["image", "subtype"])
    return df.pivot(index="image", columns="subtype", values="Label")[CLASSES]


def window(hu, level, width):
    lo, hi = level - width / 2, level + width / 2
    return (np.clip(hu, lo, hi) - lo) / (hi - lo)


def load_slice(path):
    d = pydicom.dcmread(path)
    hu = d.pixel_array.astype(np.float32) * float(d.RescaleSlope) + float(d.RescaleIntercept)
    return np.stack([window(hu, lv, w) for lv, w in WINDOWS], -1).astype(np.float32)


def build_index(labels, image_dir, n_slices, seed=0):
    """Sample slices, drop unreadable files, attach PatientID."""
    if n_slices and n_slices < len(labels):
        labels = labels.sample(n_slices, random_state=seed)
    keep, patients = [], []
    for image in labels.index:
        try:
            d = pydicom.dcmread(Path(image_dir) / f"{image}.dcm")
            d.pixel_array  # fails on corrupt files
        except Exception as e:
            print(f"skipping {image}: {type(e).__name__}")
            continue
        keep.append(image)
        patients.append(str(d.PatientID))
    out = labels.loc[keep].copy()
    out["patient"] = patients
    return out


def patient_split(index, test_size=0.15, seed=0):
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, val_idx = next(splitter.split(index, groups=index["patient"]))
    return index.iloc[train_idx], index.iloc[val_idx]


class CTDataset(Dataset):
    def __init__(self, index, image_dir, size=256, augment=False):
        self.index, self.image_dir = index, Path(image_dir)
        self.size, self.augment = size, augment

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        x = load_slice(self.image_dir / f"{self.index.index[i]}.dcm")
        x = torch.from_numpy(x).permute(2, 0, 1)  # HWC -> CHW
        x = torch.nn.functional.interpolate(
            x[None], size=(self.size, self.size), mode="bilinear", align_corners=False)[0]
        if self.augment and torch.rand(1) < 0.5:
            x = torch.flip(x, [2])
        y = torch.from_numpy(self.index[CLASSES].iloc[i].to_numpy(dtype=np.float32))
        return (x - MEAN) / STD, y
