"""Paired GREEN difference b − a with a two-level bootstrap (patients, then writer seeds; as src.common.evaluation.holm: 10,000 resamples,
seed 2026, the same seed draw for both arms; a single-decode system repeats its one file). Also reports the mean
number of clinically significant errors per report (GREEN `significant_total`).

python -m src.common.evaluation.green_delta --out X.json --a G1[,G2,G3] --b H1[,H2,H3]   (green_<name>.json files from stage 18)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.common.metrics.stats import patient_groups

BOOT, SEED = 10_000, 2026


def load(files: list[str], vols: list[str] | None) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(volumes, green [seeds, volumes], significant errors [seeds, volumes])."""
    tabs = [{r["volume"]: r for r in json.loads(Path(f).read_text())["rows"]} for f in files]
    vols = vols or sorted(tabs[0])
    return vols, np.array([[t[v]["green"] for v in vols] for t in tabs]), np.array([[t[v]["significant_total"] for v in vols] for t in tabs], float)


def delta(a: np.ndarray, b: np.ndarray, groups: np.ndarray) -> dict:
    rng = np.random.default_rng(SEED)
    pw = np.stack([np.bincount(p, minlength=groups.max() + 1) for p in rng.integers(0, groups.max() + 1, (BOOT, groups.max() + 1))])[:, groups]
    k = max(len(a), len(b))
    draws = rng.integers(0, k, (BOOT, k))
    pick = lambda x, d: x[d % len(x)].mean(0)  # seed-averaged per-volume values for one draw
    boot = np.array([((pick(b, d) - pick(a, d)) * w).sum() / w.sum() for d, w in zip(draws, pw)])
    point = float(b.mean() - a.mean())
    return {"a": float(a.mean()), "b": float(b.mean()), "delta": point, "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "p": float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--a", required=True, help="comma-separated GREEN files of the reference system (one per seed)")
    ap.add_argument("--b", required=True, help="comma-separated GREEN files of the candidate system")
    ap.add_argument("--out", type=Path, required=True)
    x = ap.parse_args()
    vols, ga, sa = load(x.a.split(","), None)
    _, gb, sb = load(x.b.split(","), vols)
    g = patient_groups(vols)
    res = {"a": x.a.split(","), "b": x.b.split(","), "volumes": len(vols), "green": delta(ga, gb, g), "significant_errors": delta(sa, sb, g)}
    x.out.parent.mkdir(parents=True, exist_ok=True)
    x.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("green", "significant_errors")}))


if __name__ == "__main__":
    main()
