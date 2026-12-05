"""Pre-specified paired contrasts with a two-level bootstrap and Holm correction within one family (test split).

Per resample: patient multiplicities (cluster bootstrap over patients, as src.common.metrics.stats) and a writer-seed draw
(3 seeds with replacement, the same draw for both arms; a system with one decode repeats it). 10,000 resamples, seed
2026; p = 2 * min(P(delta <= 0), P(delta >= 0)); Holm at alpha 0.05 over every test of the spec.
  CE_lab  macro-F1 of the RadBERT labels of the report against the official labels (compare_decodes' ce_official_macro_f1),
          from patient-weighted tp / fp / fn, averaged over the drawn seeds
  GREEN   patient-weighted mean GREEN score (green_<name>.json of stage 18), reports scored in every file

python -m src.common.evaluation.holm --spec spec.json --out result.json   (CTERG_DATASET set)
spec: {"contrasts": {"<name>": {"a": {"<seed>": decode_dir, ...}, "b": {...}}}, "green": {"<name>": {"a": {"<seed>": green_json}, "b": ...}}}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.common import paths
from src.common.evaluation.compare_decodes import references
from src.common.evaluation.generations import load_generations
from src.common.metrics import radbert_ce
from src.common.metrics.stats import patient_groups

BOOT, SEED = 10_000, 2026
_MODEL = None


def labels_of(texts: list[str]) -> np.ndarray:
    global _MODEL
    _MODEL = _MODEL or radbert_ce.load_model("cpu")
    return radbert_ce.predict(texts, _MODEL)[0].astype(int)


def cluster_weights(g: np.ndarray, n: int = BOOT, seed: int = SEED) -> np.ndarray:
    """(n, volumes) multiplicity of each volume under a patient resample."""
    rng = np.random.default_rng(seed)
    count = g.max() + 1
    picks = rng.integers(0, count, (n, count))
    return np.stack([np.bincount(p, minlength=count) for p in picks])[:, g]


def counts(Y: np.ndarray, H: np.ndarray, g: np.ndarray, P: int) -> list[np.ndarray]:
    """Per-patient tp, fp, fn (patients x findings)."""
    out = []
    for cell in ((Y == 1) & (H == 1), (Y == 0) & (H == 1), (Y == 1) & (H == 0)):
        c = np.zeros((P, Y.shape[1]))
        np.add.at(c, g, cell.astype(float))
        out.append(c)
    return out


def macro(tp, fp, fn):
    return np.where(tp == 0, 0.0, 2 * tp / np.maximum(2 * tp + fp + fn, 1)).mean(-1)


def ci(x) -> list[float]:
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def p_value(deltas: np.ndarray) -> float:
    return float(min(1.0, 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())))


def holm(pvals: dict, alpha: float = 0.05) -> dict:
    order = sorted(pvals, key=lambda k: pvals[k])
    m, out, stop = len(order), {}, False
    for i, k in enumerate(order):
        adj = min(1.0, max(pvals[k] * (m - i), max([out[j]["p_holm"] for j in order[:i]], default=0)))
        stop = stop or pvals[k] > alpha / (m - i)
        out[k] = {"p": pvals[k], "p_holm": adj, "reject": not stop}
    return out


def three(arm: dict) -> list:
    """Seed-ordered list of 3 entries; a single-entry arm repeats its one entry."""
    return [arm[k] for k in sorted(arm)] if len(arm) == 3 else [next(iter(arm.values()))] * 3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"exists, not overwritten: {a.out}")
    spec = json.loads(a.spec.read_text())
    vols, _ = references("valid")
    Y = radbert_ce.official_labels(vols, "valid").astype(int)
    g = patient_groups(vols)
    P = g.max() + 1
    W = cluster_weights(g)
    seed_draws = np.random.default_rng(SEED + 1).integers(0, 3, (BOOT, 3))
    pw = np.stack([np.bincount(g, weights=W[b], minlength=P) / np.maximum(np.bincount(g, minlength=P), 1)
                   for b in range(BOOT)])    # per-patient multiplicity
    res, pvals = {"dataset": paths.DATASET, "n_boot": BOOT, "seed": SEED, "tests": {}}, {}

    for name, c in spec.get("contrasts", {}).items():
        arms = {arm: [counts(Y, labels_of(load_generations(Path(d) / "generations.json", vols)), g, P) for d in three(c[arm])]
                for arm in ("a", "b")}
        point = {arm: float(np.mean([macro(*[x.sum(0) for x in s]) for s in arms[arm]])) for arm in arms}
        deltas = np.array([np.mean([macro(*[pw[b] @ x for x in arms["a"][s]]) for s in seed_draws[b]])
                           - np.mean([macro(*[pw[b] @ x for x in arms["b"][s]]) for s in seed_draws[b]]) for b in range(BOOT)])
        key = f"{name}-CE_lab"
        pvals[key] = p_value(deltas)
        res["tests"][key] = {"a": point["a"], "b": point["b"], "delta": point["a"] - point["b"], "ci95": ci(deltas), "p": pvals[key]}

    for name, c in spec.get("green", {}).items():
        arms = {arm: [np.array([r["green"] if r["green"] is not None else np.nan for r in json.loads(Path(f).read_text())["rows"]], float)
                      for f in three(c[arm])] for arm in ("a", "b")}
        ok = np.all([~np.isnan(x) for s in arms.values() for x in s], axis=0)
        point = {arm: float(np.mean([x[ok].mean() for x in arms[arm]])) for arm in arms}
        Wok = W[:, ok]
        mean = lambda arm, b: np.mean([(Wok[b] @ arms[arm][s][ok]) / max(Wok[b].sum(), 1) for s in seed_draws[b]])
        deltas = np.array([mean("a", b) - mean("b", b) for b in range(BOOT)])
        key = f"{name}-GREEN"
        pvals[key] = p_value(deltas)
        res["tests"][key] = {"a": point["a"], "b": point["b"], "delta": point["a"] - point["b"], "ci95": ci(deltas), "p": pvals[key],
                             "reports_scored": int(ok.sum())}

    res["holm"], res["family"] = holm(pvals), sorted(pvals)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({k: (round(v["delta"], 4), [round(x, 4) for x in v["ci95"]], round(res["holm"][k]["p_holm"], 4),
                          res["holm"][k]["reject"]) for k, v in res["tests"].items()}, indent=1))


if __name__ == "__main__":
    main()
