"""Macro/micro F1 on 0/1 label matrices and paired patient-clustered bootstrap intervals.

A patient can contribute several volumes, so confidence intervals resample patients, not volumes.
All bootstraps use 10,000 resamples with seed 2026 and report the 2.5/97.5 percentiles.
"""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np

from src.common.reports import patient_of


def per_sample_bl4(preds: Sequence[str], refs: Sequence[str]) -> list:
    """Smoothed per-sample BLEU-4 (0..1), the same call the Reg2RG protocol averages."""
    import evaluate
    bleu = evaluate.load("bleu")
    return [bleu.compute(predictions=[p], references=[r], max_order=4, smooth=True)["bleu"]
            for p, r in zip(preds, refs)]


def macro_micro(truth: np.ndarray, said: np.ndarray) -> Tuple[float, float]:
    tp = ((truth == 1) & (said == 1)).sum(0)
    fp = ((truth == 0) & (said == 1)).sum(0)
    fn = ((truth == 1) & (said == 0)).sum(0)
    denom = 2 * tp + fp + fn
    per = np.where(tp == 0, 0.0, 2 * tp / np.maximum(denom, 1))
    micro = 0.0 if tp.sum() == 0 else 2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum())
    return float(per.mean()), float(micro)


def patient_groups(volumes: Sequence[str]) -> np.ndarray:
    """Integer patient index per volume."""
    patients = sorted({patient_of(v) for v in volumes})
    index = {p: i for i, p in enumerate(patients)}
    return np.array([index[patient_of(v)] for v in volumes])


def _cluster_weights(groups: np.ndarray, n: int, seed: int) -> np.ndarray:
    """n resamples of patients with replacement, as per-patient multiplicities."""
    rng = np.random.default_rng(seed)
    count = groups.max() + 1
    picks = rng.integers(0, count, (n, count))
    return np.stack([np.bincount(p, minlength=count) for p in picks])


def _per_patient_counts(truth, said, groups):
    count = groups.max() + 1
    stats = []
    for cell in ((truth == 1) & (said == 1), (truth == 0) & (said == 1), (truth == 1) & (said == 0)):
        out = np.zeros((count, truth.shape[1]))
        np.add.at(out, groups, cell.astype(float))
        stats.append(out)
    return stats


def _macro_from_counts(tp, fp, fn):
    per = np.where(tp == 0, 0.0, 2 * tp / np.maximum(2 * tp + fp + fn, 1))
    return per.mean(-1)


def bootstrap_macro_delta_clustered(truth, said_a, said_b, groups, n=10000, seed=2026):
    """95% interval of macro-F1(a) - macro-F1(b), resampling patients."""
    weights = _cluster_weights(groups, n, seed)
    a = [weights @ c for c in _per_patient_counts(truth, said_a, groups)]
    b = [weights @ c for c in _per_patient_counts(truth, said_b, groups)]
    deltas = _macro_from_counts(*a) - _macro_from_counts(*b)
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def _micro_from_counts(tp, fp, fn):
    tp, fp, fn = tp.sum(-1), fp.sum(-1), fn.sum(-1)
    return np.where(tp == 0, 0.0, 2 * tp / np.maximum(2 * tp + fp + fn, 1))


def bootstrap_micro_delta_clustered(truth, said_a, said_b, groups, n=10000, seed=2026):
    """95% interval of micro-F1(a) - micro-F1(b), resampling patients."""
    weights = _cluster_weights(groups, n, seed)
    a = [weights @ c for c in _per_patient_counts(truth, said_a, groups)]
    b = [weights @ c for c in _per_patient_counts(truth, said_b, groups)]
    deltas = _micro_from_counts(*a) - _micro_from_counts(*b)
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def bootstrap_mean_delta_clustered(a, b, groups, n=10000, seed=2026):
    """95% interval of the per-volume mean difference a - b, resampling patients."""
    count = groups.max() + 1
    diff = np.asarray(a) - np.asarray(b)
    sums = np.bincount(groups, weights=diff, minlength=count)
    sizes = np.bincount(groups, minlength=count).astype(float)
    weights = _cluster_weights(groups, n, seed)
    means = (weights @ sums) / (weights @ sizes)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
