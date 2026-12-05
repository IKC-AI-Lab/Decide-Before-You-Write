"""Decision-level precision-recall curve of the confidence gate. A refined global decision stays `present` at threshold tau
iff its state is `present` and calibrated_probability >= tau (src.ecc.gate); precision and recall of the kept
present decisions against the dataset labels (radbert_ce.official_labels), micro over the 18 findings.

python -m src.common.evaluation.gate_curve --refined R --split valid --out X.json [--mark 0.67]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.common import paths
from src.common.clinical_f1 import LABELS
from src.common.metrics import radbert_ce


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--refined", type=Path, required=True, help="refined records root with <split>/")
    ap.add_argument("--split", default="valid")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mark", type=float, nargs="*", default=[], help="thresholds to report exactly (e.g. the chosen tau)")
    a = ap.parse_args()
    files = sorted((a.refined / a.split).glob("*.jsonl"))
    vols = [f.stem for f in files]
    Y = radbert_ce.official_labels(vols, a.split).astype(bool)
    P = np.full(Y.shape, -1.0)  # calibrated probability of present decisions, -1 elsewhere
    for i, f in enumerate(files):
        for line in f.read_text().splitlines():
            r = json.loads(line) if line.strip() else {}
            if r.get("anatomy", 0) is None and r["finding"] in LABELS and r["state"] == "present":
                P[i, LABELS.index(r["finding"])] = r["calibrated_probability"]

    def point(t: float) -> dict:
        keep = P >= max(t, 0.0)
        tp = int((keep & Y).sum())
        return {"tau": t, "kept": int(keep.sum()), "precision": tp / max(int(keep.sum()), 1), "recall": tp / max(int(Y.sum()), 1)}

    grid = [round(t, 2) for t in np.arange(0.0, 1.0, 0.02)]
    out = {"dataset": paths.DATASET, "split": a.split, "positives": int(Y.sum()), "curve": [point(t) for t in grid],
           "marked": [point(t) for t in a.mark]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    for m in [out["curve"][0]] + out["marked"]:
        print(json.dumps(m))


if __name__ == "__main__":
    main()
