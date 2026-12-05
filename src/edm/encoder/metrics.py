"""Dev metrics for the 18 global findings (logits in, binary targets)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def macro_auroc(logits: np.ndarray, target: np.ndarray) -> float:
    """Mean per-finding AUROC over findings that have both classes."""
    return float(np.mean([roc_auc_score(target[:, i], logits[:, i])
                          for i in range(target.shape[1]) if np.unique(target[:, i]).size == 2]))


def brier_micro(logits: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((1 / (1 + np.exp(-logits)) - target) ** 2))
