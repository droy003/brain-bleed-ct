# Screenshot walkthrough (in order)

## Header and ground rules
| Guide says | Meaning | Where handled |
|---|---|---|
| Three projects: brain bleed, heart ultrasound, bone age | Only brain bleed is in the screenshots | This repo |
| Code shows key blocks only | You must add dataset, loop, evaluation | data.py, train.py |
| Split by patient | Adjacent slices look alike; mixing them inflates scores | patient_split |
| Start with a subset | Prove the pipeline first | --n-slices |
| Respect licences | Publish code and results, never images | .gitignore |

## Project summary
| Item | Meaning |
|---|---|
| Task: multi-label | A slice can have several bleed types: 6 independent yes/no |
| Model: pretrained ResNet-50 | Transfer learning from ImageNet |
| Hardware: GPU | Kaggle or Colab free tier |
| Metric: log loss, AUC | Log loss judges probabilities; AUC judges ranking |

## Dataset
25,000+ exams, 4 institutions, 60+ radiologists. One DICOM per slice. Labels per slice: any, epidural, intraparenchymal, intraventricular, subarachnoid, subdural.

## Build steps
1. Reshape labels: `ID_abc_epidural` splits into image and subtype; dedupe, then pivot.
2. Hounsfield units: `HU = pixel * slope + intercept`. Example: raw 1064, slope 1, intercept -1024 gives 40 HU.
3. Three windows as RGB. Window = (level, width). Brain (40, 80) keeps 0 to 80 HU.
4. Grouped split on PatientID.
5. Six sigmoids + binary cross-entropy.
6. Report each class separately.

## Key code, line by line
| Line | What it does |
|---|---|
| imports | numpy arrays, pandas tables, pydicom reader, grouped splitter |
| read_csv | loads ID, Label |
| str.rsplit("_", n=1) | splits on the last underscore only, because image IDs contain one |
| drop_duplicates().pivot() | one row per image, one column per class |
| window() | clips to [lo, hi], scales to 0-1 |
| dcmread, pixel_array | reads header and raw pixels |
| RescaleSlope/Intercept | converts to HU |
| np.stack(..., -1) | 3 channels last (H,W,C) |
| groups = [...] | PatientID per image; stop_before_pixels reads header only |
| GroupShuffleSplit | about 15% of patients go to validation |
| resnet50(weights=...) | ImageNet-pretrained backbone |
| model.fc = Linear(..., 6) | replaces 1000-class head with 6 outputs |
| BCEWithLogitsLoss | sigmoid + BCE, numerically stable |

## Results to expect
"any" is easiest. The rarest subtype is weakest. Most slices are negative, so accuracy misleads.

## Gaps in the guide's snippet (fixed here)
- torch and torchvision never imported.
- load_slice gives H,W,C; PyTorch needs C,H,W.
- Image folder is `train/`; the Kaggle download uses `stage_2_train/`.
- No ImageNet normalisation, resizing, training loop, checkpoint or corrupt-file handling.
