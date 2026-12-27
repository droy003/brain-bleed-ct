# Build end to end

## 1. Setup
    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## 2. Check the pipeline (no real data, CPU is fine)
    python -m pytest
    python -m tests.make_fake_data
    python -m src.train --data-dir data/fake --n-slices 0 --epochs 1 --size 64 --batch-size 8 --no-pretrained --workers 0
Scores here are meaningless; you are only checking that it runs.

## 3. Train on Kaggle (avoids downloading hundreds of GB)
1. Open the competition page and accept the rules (needed for data access).
2. Create a notebook, attach the competition data.
3. Settings: enable GPU and Internet (for pretrained weights).
4. Push this repo to GitHub first, then in a cell:

        !git clone https://github.com/<you>/brain-bleed-ct.git
        %cd brain-bleed-ct
        !pip install -q pydicom
        !find /kaggle/input -name stage_2_train.csv

5. Use the folder printed by `find`:

        !python -m src.train --data-dir <folder> --n-slices 2000 --epochs 1 --out /kaggle/working/outputs

6. If that works, rerun with `--n-slices 20000 --epochs 5`.
7. Download best.pt and metrics.json from the Output panel.

Private repo: cloning needs a token; simplest is to upload the zip as a Kaggle dataset instead.

## 4. Evaluate
Read outputs/metrics.json. Check positives per class before trusting an AUC (under ~50 is noisy). Fill the README table.

## 5. Improve (one change at a time)
More slices, size 384, class weighting, neighbouring slices as channels. The competition metric is a weighted log loss with extra weight on "any"; this repo reports unweighted per-class values.
