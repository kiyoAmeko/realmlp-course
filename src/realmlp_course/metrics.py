"""Recompute hard predictions without relying on training metrics."""

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def scores(y: np.ndarray, p: np.ndarray, k: int) -> dict:
    """Return error, macro F1 and class-wise counts in label order."""
    if len(y) == 0 or y.ndim != 1 or y.shape != p.shape or k < 2:
        raise ValueError("Expected nonempty paired class vectors")
    for a in y, p:
        if a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= k:
            raise ValueError("Class index out of range")
    mat = confusion_matrix(y, p, labels=np.arange(k))
    recall = mat.diagonal() / mat.sum(axis=1).clip(1)
    count = int((p != y).sum())
    return dict(
        n=len(y),
        wrong=count,
        error=count / len(y),
        accuracy=1 - count / len(y),
        macro_f1=float(
            f1_score(
                y, p, labels=np.arange(k), average="macro", zero_division=0
            )
        ),
        confusion=mat.tolist(),
        recall=recall.tolist(),
    )
