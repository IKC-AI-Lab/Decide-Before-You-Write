"""Image-refined evidence: a ridge readout over the 18 evidence probabilities plus pooled image features.

`fit` learns the readout on train (standardised features, ridge penalty chosen on a held-out fifth,
thresholds chosen on cross-fitted train scores), saves it to REFINER and writes REFINED/train from
the cross-fitted scores, so the writer never trains on evidence better than it will meet.
`apply` scores another split (valid, dev) with the saved readout and rewrites the 18 global
records of every volume; the 7 region records are copied. Output format: evidence jsonl + manifest.json.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from src.common import paths
from src.common import clinical_f1
from src.common.reports import load_reports, patient_of, read_volume_list

LABELS = clinical_f1.LABELS
GRID = np.arange(-0.2, 1.01, 0.02)
# A finding with fewer positive training reports than this cannot be learnt by the readout: its state is "unknown"
# (never "present"), so a degenerate threshold cannot assert it for every volume. Every RadGenome finding has
# thousands of positives; on CTRG-Chest-548K several have none.
MIN_POSITIVES = 20
PENALTIES = (1.0, 10.0, 100.0, 1000.0, 1e4, 1e5)
SCHEMA_VERSION = "evidence-refiner/1.0"


def read_records(root: Path, volume: str) -> list[dict]:
    text = (root / f"{volume}.jsonl").read_text()
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def existing_volumes(volume_file: Path, records: Path) -> list[str]:
    names = [v.removesuffix(".nii.gz") for v in read_volume_list(volume_file)]
    return [v for v in names if (records / f"{v}.jsonl").is_file()]


def feature_row(records: list[dict], tokens: torch.Tensor) -> np.ndarray:
    """The 18 global probabilities in LABELS order, then the pooled image feature (mean of the stage-4 tokens)."""
    evidence = np.zeros(len(LABELS), dtype=np.float32)
    for record in records:
        if record.get("anatomy") is None and record.get("calibrated_probability") is not None:
            evidence[LABELS.index(record["finding"])] = float(record["calibrated_probability"])
    return np.hstack([evidence, tokens.float().mean(0).numpy()])


def collect(volumes: list[str], records: Path, features: Path) -> np.ndarray:
    """One row per volume of `feature_row`."""
    rows = []
    for position, volume in enumerate(volumes):
        tokens = torch.load(features / f"{volume}.nii.gz.pt", map_location="cpu", weights_only=True)["a_vis_seq"]
        rows.append(feature_row(read_records(records, volume), tokens))
        if position and position % 4000 == 0:
            print(f"  {position}/{len(volumes)}", flush=True)
    return np.stack(rows)


def standardiser(x: np.ndarray):
    """(mean, std) for z-scoring, fitted on the fit rows only.

    The probabilities live in [0, 1] and the pooled activations do not; one ridge penalty over the
    raw columns either crushes the former or leaves the latter unpenalised.
    """
    return (x.mean(axis=0, keepdims=True).astype(np.float32),
            (x.std(axis=0, keepdims=True) + 1e-6).astype(np.float32))


def ridge(x: np.ndarray, y: np.ndarray, penalty: float) -> np.ndarray:
    """Closed form; the appended bias column is not penalised."""
    x = np.hstack([x, np.ones((len(x), 1), dtype=np.float32)])
    gram = x.T @ x + penalty * np.eye(x.shape[1], dtype=np.float32)
    gram[-1, -1] -= penalty
    return np.linalg.solve(gram, x.T @ y.astype(np.float32))


def apply_ridge(weights: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.hstack([x, np.ones((len(x), 1), dtype=np.float32)]) @ weights


def _f1(tp: int, fp: int, fn: int) -> float:
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def choose_thresholds(scores: np.ndarray, y: np.ndarray) -> list[float]:
    cuts = []
    for j in range(y.shape[1]):
        best, best_f1 = 0.5, -1.0
        for cut in GRID:
            predicted = scores[:, j] >= cut
            f1 = _f1(int((predicted & (y[:, j] == 1)).sum()),
                     int((predicted & (y[:, j] == 0)).sum()),
                     int((~predicted & (y[:, j] == 1)).sum()))
            if f1 > best_f1:
                best, best_f1 = float(cut), f1
        cuts.append(best)
    return cuts


def choose_penalty(x: np.ndarray, y: np.ndarray):
    """Ridge penalty with the best macro-F1 on the last fifth of the fit rows (thresholds fitted on the rest)."""
    cut = int(len(x) * 0.8)
    if cut < 50 or cut == len(x):
        return 1.0, None
    mean, std = standardiser(x[:cut])
    fit, held = (x[:cut] - mean) / std, (x[cut:] - mean) / std
    best, best_score = 1.0, -1.0
    for penalty in PENALTIES:
        weights = ridge(fit, y[:cut], penalty)
        cuts = choose_thresholds(apply_ridge(weights, fit), y[:cut])
        decided = (apply_ridge(weights, held) >= np.asarray(cuts)).astype(int)
        score = float(np.mean([_f1(int(((y[cut:, j] == 1) & (decided[:, j] == 1)).sum()),
                                   int(((y[cut:, j] == 0) & (decided[:, j] == 1)).sum()),
                                   int(((y[cut:, j] == 1) & (decided[:, j] == 0)).sum()))
                               for j in range(y.shape[1])]))
        if score > best_score:
            best, best_score = penalty, score
    return best, best_score


def probability_from(score, cut) -> float:
    """Logistic centred on the cut, so the schema's probability field keeps the threshold decision at 0.5."""
    return float(1.0 / (1.0 + np.exp(-8.0 * (score - cut))))


def refine_records(rows: list[dict], scores: np.ndarray, cuts: list[float], run_id: str,
                   undecidable: tuple = ()) -> list[dict]:
    """Rewrite the global records of one volume from its 18 ridge `scores`; the region records are kept."""
    for record in rows:
        if record.get("anatomy") is None:
            j = LABELS.index(record["finding"])
            record["calibrated_probability"] = probability_from(scores[j], cuts[j])
            record["state"] = ("unknown" if record["finding"] in undecidable
                               else "present" if scores[j] >= cuts[j] else "absent")
            record["provenance"] = dict(record.get("provenance", {}))
            record["provenance"]["producer"] = "image-refined evidence over the anatomy readout"
            record["provenance"]["run_id"] = run_id
    return rows


def write_split(volumes: list[str], records: Path, output: Path, scores: np.ndarray,
                cuts: list[float], run_id: str, undecidable: tuple = ()) -> dict[str, int]:
    """Refine the records of each volume from `scores`. Returns record counts."""
    output.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for position, volume in enumerate(volumes):
        rows = refine_records(read_records(records, volume), scores[position], cuts, run_id, undecidable)
        for record in rows:
            family = "global" if record.get("anatomy") is None else "region"
            key = f"{family}_{record['state']}"
            counts[key] = counts.get(key, 0) + 1
        temporary = output / f"{volume}.jsonl.tmp"
        temporary.write_text("".join(json.dumps(r) + "\n" for r in rows))
        os.replace(temporary, output / f"{volume}.jsonl")
    return counts


def write_manifest(source: Path, output: Path, run_id: str, written: int, eligible: int,
                   counts: dict[str, int], cuts: list[float], features: Path) -> None:
    """The split's own evidence manifest, with the refined thresholds and counts. The writer reads
    state, run_id, split, the key order of global_thresholds and region_published_pairs."""
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["run_id"] = run_id
    manifest["state"] = "complete"
    manifest["global_thresholds"] = {finding: cuts[LABELS.index(finding)]
                                     for finding in manifest["global_thresholds"]}
    manifest["volumes_written"] = written
    manifest["volumes_in_split"] = eligible
    manifest["volumes_missing"] = eligible - written
    manifest["records_total"] = sum(counts.values())
    manifest["record_counts"] = dict(sorted(counts.items()))
    manifest["refinement"] = {
        "inputs": "18 calibrated evidence probabilities + pooled image features",
        "image_features_root": str(features),
        "target": "the findings the reference report states",
        "regional_records": "copied unchanged; the readout is global only",
    }
    temporary = output / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(temporary, output / "manifest.json")


def _defaults(args, split: str) -> None:
    args.records = args.records or paths.EVIDENCE / split
    args.features = args.features or paths.FEATURES / split
    args.volumes = args.volumes or paths.SPLITS / f"{split}_volumes.txt"
    args.output = args.output or paths.REFINED / split
    args.refiner = args.refiner or paths.REFINER


def fit(args) -> int:
    _defaults(args, "train")
    args.reports = args.reports or paths.reports_csv("train")
    volumes = existing_volumes(args.volumes, args.records)
    reports = load_reports(args.reports, volumes)
    print(f"train {len(volumes)}", flush=True)

    x = collect(volumes, args.records, args.features)
    y = np.zeros((len(volumes), len(LABELS)), dtype=np.int64)
    for position, volume in enumerate(volumes):
        stated = clinical_f1.label_text(reports[volume])
        y[position] = [stated[finding] for finding in LABELS]

    # Two patient-disjoint folds; each is scored by a model fitted on the other half.
    patients = sorted({patient_of(v) for v in volumes})
    np.random.default_rng(args.fold_seed).shuffle(patients)
    fold_a = set(patients[: len(patients) // 2])
    in_a = np.array([patient_of(v) in fold_a for v in volumes])

    penalty, penalty_score = choose_penalty(x, y)
    print(f"ridge penalty {penalty:g} chosen on a held-out fifth of train"
          + (f" (macro-F1 {penalty_score:.4f} there)" if penalty_score is not None else ""))
    scores = np.zeros_like(y, dtype=np.float32)
    for held in (True, False):
        fit_rows = in_a != held
        # Standardise on the fit half only, so the held-out half's statistics do not leak in.
        mean, std = standardiser(x[fit_rows])
        weights = ridge((x[fit_rows] - mean) / std, y[fit_rows], penalty)
        scores[~fit_rows] = apply_ridge(weights, (x[~fit_rows] - mean) / std)
    cuts = choose_thresholds(scores, y)
    minimum = getattr(args, "min_positives", MIN_POSITIVES)
    undecidable = tuple(f for j, f in enumerate(LABELS) if int(y[:, j].sum()) < minimum)
    if undecidable:
        print(f"fewer than {minimum} positive training reports, state unknown: {', '.join(undecidable)}", flush=True)

    mean, std = standardiser(x)
    full = ridge((x - mean) / std, y, penalty)

    counts = write_split(volumes, args.records, args.output, scores, cuts, args.run_id, undecidable)
    write_manifest(args.records, args.output, args.run_id, len(volumes), len(volumes),
                   counts, cuts, args.features)

    decided = (scores >= np.array(cuts)).astype(int)
    decided[:, [LABELS.index(f) for f in undecidable]] = 0
    published = np.zeros_like(y)
    for position, volume in enumerate(volumes):
        for record in read_records(args.records, volume):
            if record.get("anatomy") is None and record["state"] == "present":
                published[position, LABELS.index(record["finding"])] = 1
    before = clinical_f1.micro_macro(y.tolist(), published.tolist())
    after = clinical_f1.micro_macro(y.tolist(), decided.tolist())
    print(f"train, cross-fitted: published evidence {before['macro_f1']:.4f} -> refined {after['macro_f1']:.4f}")
    print(f"assertions {published.sum(axis=1).mean():.2f} -> {decided.sum(axis=1).mean():.2f}")

    args.refiner.parent.mkdir(parents=True, exist_ok=True)
    args.refiner.write_text(json.dumps({
        "schema_version": SCHEMA_VERSION,
        "labels": list(LABELS),
        "fitted_on_volumes": len(volumes),
        "fold_seed": args.fold_seed,
        "weights": np.asarray(full).tolist(),
        "cuts": np.asarray(cuts).tolist(),
        "penalty": float(penalty),
        "standardiser": {"mean": mean.reshape(-1).tolist(), "std": std.reshape(-1).tolist()},
        "cross_fitted": {
            "before_macro_f1": round(before["macro_f1"], 4),
            "after_macro_f1": round(after["macro_f1"], 4),
            "before_assertions": round(float(published.sum(axis=1).mean()), 2),
            "after_assertions": round(float(decided.sum(axis=1).mean()), 2),
        },
        "note": "weights: ridge on all of train (scores other splits); cuts: from cross-fitted train scores.",
        **({"undecidable": list(undecidable), "min_positives": minimum} if undecidable else {}),
    }) + "\n")
    print(f"wrote refiner to {args.refiner}; {len(volumes)} train volumes to {args.output}", flush=True)
    return 0


def load_refiner(path: Path) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """(stored json, weights, mean, std, cuts); arrays are float32 like the fit-time scoring path."""
    stored = json.loads(path.read_text())
    if stored["labels"] != list(LABELS):
        raise SystemExit(f"{path} was fitted for a different label set")
    return (stored, np.asarray(stored["weights"], dtype=np.float32),
            np.asarray(stored["standardiser"]["mean"], dtype=np.float32),
            np.asarray(stored["standardiser"]["std"], dtype=np.float32), [float(c) for c in stored["cuts"]])


def apply(args) -> int:
    _defaults(args, args.split)
    stored, weights, mean, std, cuts = load_refiner(args.refiner)

    eligible = len(read_volume_list(args.volumes))
    volumes = existing_volumes(args.volumes, args.records)
    x = collect(volumes, args.records, args.features)
    if x.shape[1] != weights.shape[0] - 1:
        raise SystemExit(f"{args.refiner} expects {weights.shape[0] - 1} features, built {x.shape[1]}")
    scores = apply_ridge(weights, (x - mean) / std)
    counts = write_split(volumes, args.records, args.output, scores, cuts, args.run_id, tuple(stored.get("undecidable", ())))
    write_manifest(args.records, args.output, args.run_id, len(volumes), eligible,
                   counts, cuts, args.features)
    print(f"reused refiner {args.refiner} (fitted on {stored['fitted_on_volumes']} volumes); "
          f"wrote {len(volumes)} {args.split} volumes to {args.output}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "apply"):
        p = sub.add_parser(name)
        if name == "apply":
            p.add_argument("--split", required=True, choices=("valid", "dev"))
        else:
            p.add_argument("--reports", type=Path, help="default: train region report csv")
            p.add_argument("--fold-seed", type=int, default=20260905)
            p.add_argument("--min-positives", type=int, default=MIN_POSITIVES,
                           help="findings with fewer positive training reports get state unknown")
        p.add_argument("--records", type=Path, help="evidence records dir; default EVIDENCE/<split>")
        p.add_argument("--features", type=Path, help="image features dir; default FEATURES/<split>")
        p.add_argument("--volumes", type=Path, help="default SPLITS/<split>_volumes.txt")
        p.add_argument("--output", type=Path, help="default REFINED/<split>")
        p.add_argument("--refiner", type=Path, help="default REFINER (written by fit, read by apply)")
        p.add_argument("--run-id", default="evidence_refine")
    args = parser.parse_args()
    return fit(args) if args.command == "fit" else apply(args)


if __name__ == "__main__":
    raise SystemExit(main())
