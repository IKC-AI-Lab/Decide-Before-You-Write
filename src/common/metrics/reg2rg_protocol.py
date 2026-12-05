"""Lexical scores under the Reg2RG evaluation protocol, so published RadGenome-ChestCT rows are comparable.

* BLEU-1..4: per sample, `max_order=n`, `smooth=True` (HuggingFace `evaluate`), then averaged. This is not
  corpus BLEU: a report whose 4-grams never match keeps a non-zero floor instead of zeroing the pooled ratio.
* METEOR and ROUGE-L: HuggingFace `evaluate`, per sample, averaged.
* CIDEr: pycocoevalcap, corpus level, on the raw text.
* No preprocessing (no lowercasing, no PTB tokenisation); everything x100.

Inputs: parallel lists of predictions and references. Outputs: dict BL1..BL4, MTR, RGL, CIDEr.
Matching the metric code does not prove that the reference text and held-out set match; say so
wherever a comparison with published numbers is printed.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.common import paths

FIXTURE_SHA256 = "887638c64cfbf10296a742bc6405f2e9a90ee2d03f19c9e3e559193299ec1599"
CTRG_FIXTURE_SHA256 = "3524613342dd9e75ed056aa1395d79d0f5dab28bba14ca23887f7ed139007b74"


def load_fixture(path: Path | None = None):
    """Reg2RG's released per-volume file of the selected dataset, hash-checked, with the RadGenome column names
    (AccNum = our volume id, GT_combined_report, Pred_combined_report, ...).

    CTRG: resources/reg2rg_ctrg_combined_reports_rm_region_text.csv (Reg2RG's results/Reg2RG_ctrg/...; its published CTRG scores come from this
    file), 361 test volumes (AccNum = the CTRG volume index, mapped to
    valid_<i>_a_1), GT_whole_report / Pred_whole_report = the region-combined reference and Reg2RG's report."""
    import pandas as pd
    ctrg = paths.DATASET == "ctrg"
    path = Path(path or (paths.REG2RG_CTRG_FIXTURE if ctrg else paths.REG2RG_FIXTURE))
    expected = CTRG_FIXTURE_SHA256 if ctrg else FIXTURE_SHA256
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise SystemExit(f"{path} has sha256 {digest}, expected the released Reg2RG file {expected}")
    frame = pd.read_csv(path)
    if ctrg:
        frame = frame.rename(columns={"GT_whole_report": "GT_combined_report", "Pred_whole_report": "Pred_combined_report"})
        frame["AccNum"] = [f"valid_{int(a)}_a_1.nii.gz" for a in frame["AccNum"]]
    return frame


def score_detailed(predictions: Sequence[str], references: Sequence[str]) -> Tuple[Dict[str, float], List[float]]:
    """(scores x100 keyed BL1..BL4, MTR, RGL, CIDEr; per-sample BLEU-4 in 0..1)."""
    import evaluate
    from pycocoevalcap.cider.cider import Cider

    # The metric modules import their backends lazily; import them here so a missing one fails now,
    # not hundreds of samples into a run.
    import absl  # noqa: F401
    import nltk  # noqa: F401
    import rouge_score  # noqa: F401

    if len(predictions) != len(references):
        raise ValueError(f"{len(predictions)} predictions against {len(references)} references")

    bleu = evaluate.load("bleu")
    meteor = evaluate.load("meteor")
    rouge = evaluate.load("rouge")

    per_n: Dict[int, List[float]] = {n: [] for n in range(1, 5)}
    meteors: List[float] = []
    rouges: List[float] = []
    for prediction, reference in zip(predictions, references):
        wrapped = [[reference]]
        for n in range(1, 5):
            # An empty report scores 0; the `evaluate` BLEU divides by its length (ZeroDivisionError).
            per_n[n].append(bleu.compute(predictions=[prediction], references=wrapped,
                                         max_order=n, smooth=True)["bleu"] if prediction.split() else 0.0)
        meteors.append(meteor.compute(predictions=[prediction], references=wrapped)["meteor"])
        rouges.append(rouge.compute(predictions=[prediction], references=wrapped)["rougeL"])

    keys = [str(i) for i in range(len(references))]
    cider, _ = Cider().compute_score({k: [references[i]] for i, k in enumerate(keys)},
                                     {k: [predictions[i]] for i, k in enumerate(keys)})

    out = {f"BL{n}": float(np.mean(per_n[n])) * 100 for n in range(1, 5)}
    out["MTR"] = float(np.mean(meteors)) * 100
    out["RGL"] = float(np.mean(rouges)) * 100
    out["CIDEr"] = float(cider) * 100
    return out, per_n[4]


def score(predictions: Sequence[str], references: Sequence[str]) -> Dict[str, float]:
    return score_detailed(predictions, references)[0]


def score_pinned(job: dict):
    """Pool worker: score inside a private offline cache so the pinned evaluate/nltk copies never replace
    the HF cache the CE classifier reads in the parent process.

    job: {name, hyps, refs, cache}; optional `bleu4_refs` adds per-sample BLEU-4 against a second reference.
    Returns (name, scores, per-sample BLEU-4, per-sample BLEU-4 against bleu4_refs or None).
    """
    from src.common.metrics.environment import pin_environment
    pin_environment(Path(job["cache"]), job["name"])
    scores, per_sample = score_detailed(job["hyps"], job["refs"])
    extra = None
    if job.get("bleu4_refs") is not None:
        from src.common.metrics.stats import per_sample_bl4
        extra = per_sample_bl4(job["hyps"], job["bleu4_refs"])
    return job["name"], scores, per_sample, extra
