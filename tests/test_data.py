import numpy as np
import pandas as pd

from src.data import CLASSES, load_labels, patient_split, window


def test_window_range():
    out = window(np.array([-1000.0, 40.0, 1000.0]), 40, 80)
    assert out.tolist() == [0.0, 0.5, 1.0]


def test_labels_drop_duplicates(tmp_path):
    rows = [(f"ID_a_{c}", 0) for c in CLASSES]
    pd.DataFrame(rows + rows[:2], columns=["ID", "Label"]).to_csv(tmp_path / "l.csv", index=False)
    assert load_labels(tmp_path / "l.csv").shape == (1, 6)


def test_no_patient_leakage():
    df = pd.DataFrame({"patient": [f"p{i // 4}" for i in range(80)]})
    train, val = patient_split(df)
    assert not set(train.patient) & set(val.patient)
