"""Calibration: ECE (15 equal-width bins, pooled over the 18 global findings) and Brier of global record scores vs the dataset's
labels (official CT-RATE labels; CTRG: RadBERT labels of the full reference report = radbert_ce.official_labels).

python -m src.common.evaluation.ece --split valid --out X.json NAME=RECORDS_DIR ...   (each NAME is scored on `probability` and
`calibrated_probability`)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.common import paths
from src.common.clinical_f1 import LABELS
from src.common.metrics import radbert_ce


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="valid")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("roots", nargs="+")
    a = ap.parse_args()
    res = {"dataset": paths.DATASET, "split": a.split, "bins": 15, "systems": {}}
    for spec in a.roots:
        name, d = spec.split("=", 1)
        files = sorted(Path(d).glob("*.jsonl"))
        vols = [f.stem for f in files]
        Y = radbert_ce.official_labels(vols, a.split).astype(int)
        P = {"probability": np.full(Y.shape, np.nan), "calibrated_probability": np.full(Y.shape, np.nan)}
        for i, f in enumerate(files):
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("anatomy") is None and r["finding"] in LABELS:
                    for k in P:
                        if r.get(k) is not None:
                            P[k][i, LABELS.index(r["finding"])] = r[k]
        out = {}
        for k, p in P.items():
            m = ~np.isnan(p)
            if m.any():
                out[k] = {"ece": ece(p[m], Y[m]), "brier": float(np.mean((p[m] - Y[m]) ** 2)), "n": int(m.sum())}
        res["systems"][name] = out
        print(name, json.dumps(out))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
