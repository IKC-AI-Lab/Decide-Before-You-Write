"""Support labels: agreement between a claim and the model's own evidence for the same finding."""
from __future__ import annotations

LABELS = ("supported", "weakly_supported", "contradicted", "unsupported", "contextual")
GLOBAL_THRESHOLD = 0.5      # refined records: calibrated_probability is centred on the cut (evidence.refine.probability_from)
DEFAULT_MARGIN = 0.10       # |p - threshold| below this counts as near the decision boundary


def decision_threshold(manifest: dict, finding: str, anatomy: str | None = None) -> float | None:
    """Threshold the record's state was decided with.

    Region records use manifest `region_thresholds`. Global records of a refined export (manifest has
    `refinement`) are decided at 0.5 on calibrated_probability; its `global_thresholds` are cuts on the
    ridge score, not on that probability. Unrefined exports decide at `global_thresholds`.
    """
    if anatomy is not None:
        return manifest.get("region_thresholds", {}).get(finding)
    if "refinement" in manifest:
        return GLOBAL_THRESHOLD
    return manifest.get("global_thresholds", {}).get(finding)


def label_claim(polarity: str, record: dict | None, threshold: float | None, margin: float = DEFAULT_MARGIN) -> dict:
    """Label one (sentence, finding) claim against its evidence record (None when the record is missing)."""
    state = record.get("state") if record else "missing"
    probability = record.get("calibrated_probability") if record else None
    base = {"evidence_state": state, "calibrated_probability": probability, "threshold": threshold, "near_threshold": None}
    if state not in ("present", "absent") or probability is None:
        return {**base, "label": "unsupported"}
    near = threshold is not None and abs(probability - threshold) < margin
    if state != polarity:
        return {**base, "label": "contradicted", "near_threshold": near}
    return {**base, "label": "weakly_supported" if near else "supported", "near_threshold": near}
