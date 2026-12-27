# Common mistakes

## From the guide
| Mistake | Symptom | Fix |
|---|---|---|
| Split by slice | Validation score too good | Group by PatientID |
| Raw pixels or one window | Subtle bleeds missed | HU + 3 windows |
| Softmax | Only one bleed type possible | 6 sigmoids + BCE |
| Pivot with duplicates | ValueError: duplicate entries | drop_duplicates first |

## Others to watch
| Mistake | Fix |
|---|---|
| Reporting accuracy | Log loss and AUC per class |
| H,W,C into PyTorch | permute(2, 0, 1) |
| Sigmoid before BCEWithLogitsLoss | Pass raw logits |
| Augmenting validation | Augment training only |
| One corrupt DICOM stops the run | Skip and log it |
| Wrong image folder | stage_2_train/ |
| Choosing the model on validation, then quoting it as test performance | Hold out a third patient group |
| Committing data, weights or kaggle.json | .gitignore; check git status |
