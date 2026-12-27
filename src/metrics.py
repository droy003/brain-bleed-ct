import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from .data import CLASSES


def per_class_metrics(y_true, y_prob):
    rows = {}
    for i, name in enumerate(CLASSES):
        t, p = y_true[:, i], np.clip(y_prob[:, i], 1e-7, 1 - 1e-7)
        rows[name] = {
            "positives": int(t.sum()),
            "log_loss": float(log_loss(t, p, labels=[0, 1])),
            # AUC is undefined when only one class is present
            "auc": float(roc_auc_score(t, p)) if len(np.unique(t)) == 2 else None,
        }
    return rows
