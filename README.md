# Brain Bleed Detection on CT

Multi-label classifier (ResNet-50) predicting intracranial hemorrhage (any + 5 subtypes) per head CT slice.

**Research and education only. Not a medical device.**

## Pipeline
DICOM -> Hounsfield units -> 3 windows -> patient-level split -> ResNet-50 (6 sigmoid outputs) -> log loss + AUC per class

## Run
    pip install -r requirements.txt
    python -m pytest
    python -m src.train --data-dir /path/to/rsna-data
    python -m src.predict /path/to/slice.dcm

## Data
[RSNA Intracranial Hemorrhage Detection](https://www.kaggle.com/c/rsna-intracranial-hemorrhage-detection).
Non-commercial use only, no redistribution. No data is included in this repo.

## Results
Fill in from `outputs/metrics.json` after training.

| Class | Positives (val) | Log loss | AUC |
|---|---|---|---|
| any | | | |
| epidural | | | |
| intraparenchymal | | | |
| intraventricular | | | |
| subarachnoid | | | |
| subdural | | | |

## Limitations
2D slices only (no neighbouring-slice context), trained on a subset, no external validation.
