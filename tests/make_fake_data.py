"""Synthetic DICOMs to check the pipeline runs. Contains no real patient data."""
from pathlib import Path

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from src.data import CLASSES

root = Path("data/fake")
(root / "stage_2_train").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
lines = ["ID,Label"]
for i in range(48):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    d = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
    d.PatientID = f"P{i // 4}"
    d.Rows = d.Columns = 64
    d.SamplesPerPixel, d.PhotometricInterpretation = 1, "MONOCHROME2"
    d.BitsAllocated, d.BitsStored, d.HighBit, d.PixelRepresentation = 16, 16, 15, 1
    d.RescaleSlope, d.RescaleIntercept = 1, -1024
    d.PixelData = rng.integers(900, 1200, (64, 64), dtype=np.int16).tobytes()
    d.save_as(root / "stage_2_train" / f"ID_{i:04d}.dcm")
    y = {c: int(rng.random() < 0.3) for c in CLASSES}
    lines += [f"ID_{i:04d}_{c},{y[c]}" for c in CLASSES]
(root / "stage_2_train.csv").write_text("\n".join(lines))
print("wrote", root)
