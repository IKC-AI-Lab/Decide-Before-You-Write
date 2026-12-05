"""Publish calibrated evidence records (25 per volume: 18 global findings + 7 region pairs) for one split.

Inputs: the anatomy readout checkpoint, global calibrator, fine masks, region targets, inventory. The decision
parameters (global
thresholds, region Platt calibrators, publishable anatomy-finding pairs) are fitted on the fit split on first use
and stored at --decisions; later runs reuse them. Run train first (it fits), then dev and valid.
Output: <output-root>/<volume>.jsonl (one JSON record per line, validated against configs/evidence_record.schema.json)
and manifest.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from jsonschema import Draft202012Validator

from src.common import paths
from src.common.reports import patient_of
from src.edm.calibration import fit_affine, sigmoid
from src.edm.data import UNKNOWN, read_inventory, usable_volumes
from src.edm.inference import file_sha256, load_readout, predict
from src.edm.encoder.model import load_label_table

SCHEMA_VERSION = "1.0.0"
SCHEMA = paths.REPO_ROOT / "configs" / "evidence_record.schema.json"


def best_threshold(probability: np.ndarray, target: np.ndarray) -> float:
    """Operating point maximising F1 on the fitting data (candidates: probabilities rounded to 3 decimals)."""
    candidates = np.unique(np.round(probability, 3))
    if candidates.size == 0:
        return 0.5
    best, chosen = -1.0, 0.5
    for candidate in candidates:
        predicted = probability >= candidate
        true_positive = float((predicted & (target > 0.5)).sum())
        if true_positive == 0:
            continue
        precision = true_positive / max(float(predicted.sum()), 1.0)
        recall = true_positive / max(float((target > 0.5).sum()), 1.0)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        if f1 > best:
            best, chosen = f1, float(candidate)
    return chosen


def load_decisions(path: Path, min_support: int) -> dict:
    """Stored decision parameters with their pair tables as dicts keyed by (anatomy channel, finding)."""
    stored = json.loads(path.read_text())
    support = {(int(c), int(f)): int(v) for c, f, v in stored["support"]}
    return {
        "stored": stored, "global_thresholds": stored["global_thresholds"],
        "region_thresholds": stored["region_thresholds"], "region_parameters": stored["region_parameters"],
        "publishable": {(int(c), int(f)) for c, f in stored["publishable"]}, "support": support,
        "negatives": {(int(c), int(f)): int(v) for c, f, v in stored["negatives"]},
        "with_support": {k for k, v in support.items() if v >= min_support},
    }


def published_pairs(publishable: set, support: dict, negatives: dict, anatomies: list[str],
                    columns: list[str]) -> list[dict]:
    """Slot order of the published region pairs (most supported first, ties by name), as in the records manifest."""
    return sorted(({"anatomy": anatomies[c], "finding": columns[f], "support": support[(c, f)],
                    "negative_rate": negatives[(c, f)] / support[(c, f)]} for c, f in publishable),
                  key=lambda r: (-r["support"], r["anatomy"], r["finding"]))


def patient_or_volume(volume: str) -> str:
    """Patient id of a RadGenome volume name; any other name stands for its own patient."""
    try:
        return patient_of(volume)
    except ValueError:
        return volume


def volume_records(volume: str, main: np.ndarray, cells: np.ndarray, available: np.ndarray, *, columns: list[str],
                   anatomies: list[str], mask_indices: list[int], calibrator: dict, decisions: dict,
                   provenance: dict, mask_name: str) -> list[dict]:
    """The 25 records of one volume: global logits `main` (labels,), cell logits (regions, labels), availability."""
    records = []
    for index, column in enumerate(columns):
        parameters = calibrator["parameters"][column]
        raw = main[index]
        probability = float(sigmoid(raw * parameters["scale"] + parameters["shift"]))
        state = "present" if probability >= decisions["global_thresholds"][column] else "absent"
        records.append({
            "schema_version": SCHEMA_VERSION, "volume_id": volume, "patient_id": patient_or_volume(volume),
            "finding": column, "anatomy": None, "state": state, "probability": float(sigmoid(raw)),
            "calibrated_probability": probability,
            # Spread across checkpoints; with the single checkpoint it is identically zero.
            "uncertainty": 0.0, "spatial_reference": None, "provenance": provenance})
    for channel, finding in sorted(decisions["publishable"]):
        column = columns[finding]
        if column not in decisions["region_parameters"]:
            continue
        is_available = bool(available[channel] > 0)
        raw = cells[channel, finding]
        parameters = decisions["region_parameters"][column]
        probability = float(sigmoid(raw * parameters["scale"] + parameters["shift"]))
        # An anatomy without a mask is unknown, never a negative claim.
        state = (("present" if probability >= decisions["region_thresholds"][column] else "absent")
                 if is_available else "unknown")
        records.append({
            "schema_version": SCHEMA_VERSION, "volume_id": volume, "patient_id": patient_or_volume(volume),
            "finding": column, "anatomy": anatomies[channel], "state": state, "probability": float(sigmoid(raw)),
            "calibrated_probability": probability if is_available else None, "uncertainty": 0.0,
            # Index into the 210-channel inventory order of the named mask file, not the 195-anatomy index.
            "spatial_reference": f"{mask_name}/{volume}.npz#channel={mask_indices[channel]}",
            "provenance": provenance})
    return records


def record_provenance(checkpoint_sha: str, run_id: str) -> dict:
    # The schema holds one checkpoint hash; the archived records carry the hash of the sorted hash list.
    return {"producer": "anatomy readout (region-supervised ensemble)", "run_id": run_id,
            "checkpoint_sha256": hashlib.sha256(checkpoint_sha.encode()).hexdigest(), "source_modality": "ct_image"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", required=True, choices=("train", "dev", "valid"))
    parser.add_argument("--emit-volumes", type=Path, help="default: <splits>/<split>_volumes.txt")
    parser.add_argument("--output-root", type=Path, help="default: <evidence>/<split>")
    parser.add_argument("--run-id", help="default: evidence_<split>")
    parser.add_argument("--fit-volumes", type=Path, default=paths.SPLITS / "dev_volumes.txt",
                        help="volumes on which thresholds and the region calibrator are fitted (never valid)")
    parser.add_argument("--validate-volumes", type=Path, default=paths.SPLITS / "train_calibration_validation_1200.txt",
                        help="held-out volumes on which the fitted region calibrator is measured")
    parser.add_argument("--volume-root", type=Path, default=paths.VOLUME_CACHE)
    parser.add_argument("--mask-root", type=Path, default=paths.FINE_MASKS)
    parser.add_argument("--target-root", type=Path, default=paths.REGION_TARGETS)
    parser.add_argument("--train-labels", type=Path, help="default: CT-RATE train labels")
    parser.add_argument("--valid-labels", type=Path, help="default: CT-RATE valid labels")
    parser.add_argument("--checkpoint", type=Path, default=paths.READOUT_CKPT)
    parser.add_argument("--global-calibrator", type=Path, default=paths.CALIBRATOR)
    parser.add_argument("--decisions", type=Path, default=paths.DECISIONS,
                        help="loaded if present, fitted and written otherwise")
    parser.add_argument("--region-inventory", type=Path, default=paths.ANATOMY_INVENTORY)
    parser.add_argument("--schema", type=Path, default=SCHEMA)
    parser.add_argument("--min-support", type=int, default=50, help="known-status volumes a pair needs")
    parser.add_argument("--min-negative-rate", type=float, default=0.10,
                        help="a pair is published only if this fraction of its known cells is negative "
                             "(region targets are mostly positive; without this the records assert presence)")
    parser.add_argument("--min-negative-volumes", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    started = time.time()
    run_id = args.run_id or f"evidence_{args.split}"
    output_root = args.output_root or paths.EVIDENCE / args.split
    emit_file = args.emit_volumes or paths.SPLITS / f"{args.split}_volumes.txt"
    device = torch.device("cuda")

    mask_indices, anatomies = read_inventory(args.region_inventory)
    validator = Draft202012Validator(json.loads(args.schema.read_text()))
    calibrator = json.loads(args.global_calibrator.read_text())
    labels, columns = load_label_table(args.train_labels or paths.label_csv("train"),
                                       args.valid_labels or paths.label_csv("valid"))
    if columns != calibrator["labels"]:
        raise RuntimeError("label order differs from the calibrator")

    fit_volumes = usable_volumes(args.fit_volumes, labels, args.volume_root, args.mask_root, args.target_root)
    emit_volumes = usable_volumes(emit_file, labels, args.volume_root, args.mask_root)
    print(f"fit on {len(fit_volumes)} volumes, emit for {len(emit_volumes)}", flush=True)

    checkpoint_sha = file_sha256(args.checkpoint)
    provenance = record_provenance(checkpoint_sha, run_id)
    record_sha = provenance["checkpoint_sha256"]
    model, _ = load_readout(args.checkpoint, len(columns), len(mask_indices), device)

    def infer(names: list[str]) -> dict[str, np.ndarray]:
        return predict(model, names, volume_root=args.volume_root, mask_root=args.mask_root,
                       target_root=args.target_root, mask_indices=mask_indices, labels=len(columns),
                       batch=args.batch, workers=args.workers, device=device, want_cells=True)

    # Decision parameters belong to the trained system, not to the volumes being exported.
    if args.decisions.is_file():
        decided = load_decisions(args.decisions, args.min_support)
        stored = decided["stored"]
        global_thresholds, region_thresholds = decided["global_thresholds"], decided["region_thresholds"]
        region_parameters, publishable = decided["region_parameters"], decided["publishable"]
        dropped_for_imbalance, region_validation = stored["dropped_for_imbalance"], stored["region_validation"]
        support, negatives, with_support = decided["support"], decided["negatives"], decided["with_support"]
        print(f"reusing decision parameters from {args.decisions} (fitted on {stored['fitted_on']}, "
              f"{len(publishable)} publishable pairs)", flush=True)
    else:
        fit = infer(fit_volumes)
        fit_target = labels.loc[fit_volumes, columns].to_numpy(dtype=np.float32)
        fit_cellt = fit["cell_targets"]
        known = fit_cellt != UNKNOWN

        global_thresholds = {}
        for index, column in enumerate(columns):
            parameters = calibrator["parameters"][column]
            probability = sigmoid(fit["main"][:, index] * parameters["scale"] + parameters["shift"])
            global_thresholds[column] = best_threshold(probability, fit_target[:, index])

        support, negatives = defaultdict(int), defaultdict(int)
        for channel, finding in zip(*np.where(known.any(0))):
            cells = known[:, channel, finding]
            support[(int(channel), int(finding))] = int(cells.sum())
            negatives[(int(channel), int(finding))] = int((fit_cellt[cells, channel, finding] == 0).sum())
        with_support = {k for k, v in support.items() if v >= args.min_support}
        publishable = {k for k in with_support if negatives[k] >= args.min_negative_volumes
                       and negatives[k] / support[k] >= args.min_negative_rate}
        dropped_for_imbalance = sorted(
            ({"anatomy": anatomies[c], "finding": columns[f], "support": support[(c, f)],
              "negatives": negatives[(c, f)], "negative_rate": negatives[(c, f)] / support[(c, f)]}
             for c, f in with_support - publishable), key=lambda r: -r["support"])
        findings_present = sorted({f for _, f in publishable})
        print(f"pairs with support {len(with_support)}; publishable {len(publishable)} over "
              f"{len(findings_present)} findings", flush=True)

        # One Platt calibrator and threshold per finding, pooled over its publishable anatomies.
        region_parameters, region_thresholds = {}, {}
        for finding in findings_present:
            pairs = [(c, finding) for c, f in publishable if f == finding]
            logit = np.concatenate([fit["cells"][:, c, finding][known[:, c, finding]] for c, _ in pairs])
            truth = np.concatenate([fit_cellt[:, c, finding][known[:, c, finding]] for c, _ in pairs]).astype(np.float64)
            if truth.size < 50 or truth.min() == truth.max():
                continue
            scale, shift = fit_affine(logit, truth, shift=True)
            region_parameters[columns[finding]] = {"scale": scale, "shift": shift}
            region_thresholds[columns[finding]] = best_threshold(sigmoid(logit * scale + shift), truth)

        # The calibrator is fitted on the fit split, so its quality is measured on held-out volumes.
        validation = infer(usable_volumes(args.validate_volumes, labels, args.volume_root, args.mask_root,
                                          args.target_root))
        val_known = validation["cell_targets"] != UNKNOWN
        region_validation = {}
        for finding_index, column in enumerate(columns):
            pairs = [c for c, f in publishable if f == finding_index]
            if column not in region_parameters or not pairs:
                continue
            mask = np.zeros_like(val_known[:, :, finding_index], dtype=bool)
            mask[:, pairs] = True
            mask &= val_known[:, :, finding_index] & (validation["available"] > 0)
            if mask.sum() < 30:
                continue
            raw = validation["cells"][:, :, finding_index][mask]
            truth = validation["cell_targets"][:, :, finding_index][mask].astype(np.float64)
            parameters = region_parameters[column]
            region_validation[column] = {
                "held_out_cells": int(mask.sum()), "positive_rate": float(truth.mean()),
                "brier_uncalibrated": float(np.mean((sigmoid(raw) - truth) ** 2)),
                "brier_calibrated": float(np.mean((sigmoid(raw * parameters["scale"] + parameters["shift"])
                                                   - truth) ** 2))}
        args.decisions.parent.mkdir(parents=True, exist_ok=True)
        args.decisions.write_text(json.dumps({
            "schema_version": "evidence-decisions/1.0", "fitted_on": str(args.fit_volumes),
            "validated_on": str(args.validate_volumes), "min_support": args.min_support,
            "min_negative_rate": args.min_negative_rate, "min_negative_volumes": args.min_negative_volumes,
            "global_thresholds": global_thresholds, "region_thresholds": region_thresholds,
            "region_parameters": region_parameters, "publishable": sorted([int(c), int(f)] for c, f in publishable),
            "support": sorted([int(c), int(f), int(v)] for (c, f), v in support.items()),
            "negatives": sorted([int(c), int(f), int(v)] for (c, f), v in negatives.items()),
            "dropped_for_imbalance": dropped_for_imbalance, "region_validation": region_validation,
        }, indent=2) + "\n")
        print(f"wrote decision parameters to {args.decisions}", flush=True)

    emit = infer(emit_volumes)
    output_root.mkdir(parents=True, exist_ok=True)
    decisions = {"global_thresholds": global_thresholds, "region_thresholds": region_thresholds,
                 "region_parameters": region_parameters, "publishable": publishable}
    counts: dict[str, int] = defaultdict(int)
    validated = 0
    for row, volume in enumerate(emit_volumes):
        records = volume_records(volume, emit["main"][row], emit["cells"][row], emit["available"][row],
                                 columns=columns, anatomies=anatomies, mask_indices=mask_indices,
                                 calibrator=calibrator, decisions=decisions, provenance=provenance,
                                 mask_name=args.mask_root.name)
        for record in records:
            counts[f"{'global' if record['anatomy'] is None else 'region'}_{record['state']}"] += 1
        if validated < 25:
            for record in records[:3] + records[-3:]:
                validator.validate(record)
            validated += 1
        temporary = output_root / f"{volume}.jsonl.tmp"
        temporary.write_text("".join(json.dumps(r) + "\n" for r in records))
        os.replace(temporary, output_root / f"{volume}.jsonl")
        if (row + 1) % 200 == 0:
            print(f"{time.strftime('%H:%M:%S')} emitted {row + 1}/{len(emit_volumes)}", flush=True)

    total = sum(counts.values())
    manifest = {
        "schema_version": "d5-evidence-emission/1.0", "state": "complete", "run_id": run_id, "split": args.split,
        "volumes_written": len(emit_volumes), "records_total": total,
        "records_per_volume": total / max(len(emit_volumes), 1), "record_counts": dict(sorted(counts.items())),
        "record_schema": str(args.schema), "schema_validated_volumes": validated, "global_findings": len(columns),
        "global_thresholds": global_thresholds, "region_pairs_possible": len(anatomies) * len(columns),
        "region_pairs_with_any_training_support": len(support), "region_pairs_with_support": len(with_support),
        "region_pairs_published": len(publishable), "region_min_support_volumes": args.min_support,
        "region_min_negative_rate": args.min_negative_rate, "region_min_negative_volumes": args.min_negative_volumes,
        "region_pairs_dropped_for_imbalance": len(dropped_for_imbalance),
        "region_pairs_dropped_detail": dropped_for_imbalance[:40],
        "region_published_pairs": published_pairs(publishable, support, negatives, anatomies, columns),
        "region_findings_published": sorted(region_parameters), "region_calibrator": region_parameters,
        "region_calibrator_fitted_on": str(args.fit_volumes),
        "region_calibrator_validated_on_held_out": region_validation, "region_thresholds": region_thresholds,
        "ensemble_checkpoint_sha256": record_sha,
        "constituent_checkpoints": [{"path": str(args.checkpoint), "sha256": checkpoint_sha}],
        "global_calibrator": str(args.global_calibrator), "duration_seconds": time.time() - started,
    }
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items()
                      if k not in {"region_calibrator", "global_thresholds", "region_thresholds"}}, indent=2),
          flush=True)


if __name__ == "__main__":
    main()
