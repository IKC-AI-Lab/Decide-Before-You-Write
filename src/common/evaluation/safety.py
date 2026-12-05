"""Report-level safety: per report, false stated findings (stated by the ECC extractor, official label 0) and false
denials (denied, official label 1); micro precision / recall / F1 of the stated findings against the official labels.

python -m src.common.evaluation.safety --split valid --out X.json NAME=DECODE_DIR ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.common import paths
from src.common import clinical_f1
from src.common.clinical_f1 import LABELS
from src.common.evaluation.generations import load_generations
from src.common.metrics import radbert_ce
from src.ecc.completion import negated_by_narrative


def metrics(texts, Y) -> dict:
    fs, fd, tp, fp, fn = [], [], 0, 0, 0
    for t, y in zip(texts, Y):
        lab = clinical_f1.label_text(t)
        stated = {f for f, v in lab.items() if v == 1}
        denied = negated_by_narrative(t) - stated
        s = np.array([f in stated for f in LABELS])
        fs.append(int((s & (y == 0)).sum()))
        fd.append(sum(1 for f in denied if y[LABELS.index(f)] == 1))
        tp += int((s & (y == 1)).sum()); fp += int((s & (y == 0)).sum()); fn += int((~s & (y == 1)).sum())
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"false_stated": float(np.mean(fs)), "false_denied": float(np.mean(fd)), "total": float(np.mean(fs) + np.mean(fd)),
            "precision": P, "recall": R, "micro_f1": 2 * P * R / max(P + R, 1e-9), "reports": len(texts)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="valid")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("systems", nargs="+")
    a = ap.parse_args()
    first, res = None, {"dataset": paths.DATASET, "split": a.split, "systems": {}}
    for spec in a.systems:
        name, d = spec.split("=", 1)
        rows = json.loads((Path(d) / "generations.json").read_text())
        rows = rows["generations"] if isinstance(rows, dict) else rows
        vols = sorted(r.get("volume") or r.get("evidence_source") for r in rows)
        first = first or vols
        texts = load_generations(Path(d) / "generations.json", first)
        Y = radbert_ce.official_labels(first, a.split).astype(int)
        res["systems"][name] = metrics(texts, Y)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    for k, v in res["systems"].items():
        print(k, {m: round(x, 4) for m, x in v.items()})


if __name__ == "__main__":
    main()
