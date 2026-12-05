"""Paired RaTEScore deltas: candidate_seed<S> minus a reference (per seed when exported per seed), patient-clustered
bootstrap (10,000 resamples, seed 2026), from <out>/texts.json and <out>/scores_ratescore.json.

    python -m src.common.evaluation.ratescore_pair <out_dir> <reference name> <candidate name>
    -> <out_dir>/ratescore_<candidate>_vs_<reference>.json
"""
import json
import sys
from pathlib import Path

import numpy as np

from src.common.metrics.stats import bootstrap_mean_delta_clustered

SEEDS = (42, 7, 123)


def main() -> None:
    out, ref, cand = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    groups = np.asarray(json.loads((out / "texts.json").read_text())["groups"])
    scores = {k: np.asarray(v, float) for k, v in json.loads((out / "scores_ratescore.json").read_text()).items()}
    result = {}
    for s in SEEDS:
        a, b = scores[f"{cand}_seed{s}"], scores.get(f"{ref}_seed{s}", scores.get(ref))
        result[f"seed{s}"] = {"delta": float((a - b).mean()),
                              "ci95": bootstrap_mean_delta_clustered(a, b, groups, 10000, 2026)}
    (out / f"ratescore_{cand}_vs_{ref}.json").write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(json.dumps(result, default=float))


if __name__ == "__main__":
    main()
