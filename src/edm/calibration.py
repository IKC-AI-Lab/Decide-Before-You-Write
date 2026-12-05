"""Per-finding Platt calibration of the anatomy readout global logits, cross-fitted on dev.

Reads the anatomy readout checkpoint and dev volumes; writes the calibrator JSON ({labels, parameters: finding -> scale,
shift})
and a metrics JSON. Dev is split into two patient-disjoint folds so the reported numbers come from calibrators that
never saw the volume they score; the published parameters are refitted on all of dev.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from src.common import paths
from src.common.reports import patient_of
from src.edm.data import read_inventory, usable_volumes
from src.edm.inference import file_sha256, load_readout, predict
from src.edm.encoder.metrics import macro_auroc
from src.edm.encoder.model import load_label_table

BRIER_GATE = 0.1540759353


def fit_affine(logit: np.ndarray, target: np.ndarray, shift: bool) -> tuple[float, float]:
    """LBFGS fit of sigmoid(scale * logit + shift) on NLL; `shift=False` pins the shift at 0 (temperature scaling)."""
    x = torch.from_numpy(logit.astype(np.float64))
    y = torch.from_numpy(target.astype(np.float64))
    scale = torch.ones(1, dtype=torch.float64, requires_grad=True)
    offset = torch.zeros(1, dtype=torch.float64, requires_grad=shift)
    optimiser = torch.optim.LBFGS([scale, offset] if shift else [scale], lr=0.1, max_iter=400)

    def closure():
        optimiser.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x * scale + offset, y)
        loss.backward()
        return loss

    optimiser.step(closure)
    return float(scale.detach()), float(offset.detach())


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--volume-root", type=Path, default=paths.VOLUME_CACHE)
    parser.add_argument("--mask-root", type=Path, default=paths.FINE_MASKS)
    parser.add_argument("--target-root", type=Path, default=paths.REGION_TARGETS)
    parser.add_argument("--dev-volumes", type=Path, default=paths.SPLITS / "dev_volumes.txt")
    parser.add_argument("--train-labels", type=Path, help="default: CT-RATE train labels")
    parser.add_argument("--valid-labels", type=Path, help="default: CT-RATE valid labels")
    parser.add_argument("--checkpoint", type=Path, default=paths.READOUT_CKPT)
    parser.add_argument("--region-inventory", type=Path, default=paths.ANATOMY_INVENTORY)
    parser.add_argument("--calibrator-output", type=Path, default=paths.CALIBRATOR)
    parser.add_argument("--output", type=Path, help="metrics JSON (default: next to the calibrator)")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--fold-seed", type=int, default=20260904)
    args = parser.parse_args()
    started = time.time()
    device = torch.device("cuda")

    mask_indices, _ = read_inventory(args.region_inventory)
    labels, columns = load_label_table(args.train_labels or paths.label_csv("train"),
                                       args.valid_labels or paths.label_csv("valid"))
    dev = usable_volumes(args.dev_volumes, labels, args.volume_root, args.mask_root, args.target_root)
    target = labels.loc[dev, columns].to_numpy(dtype=np.float32)

    patients = sorted({patient_of(v) for v in dev})
    np.random.default_rng(args.fold_seed).shuffle(patients)
    fold_of_patient = {p: int(i >= len(patients) // 2) for i, p in enumerate(patients)}
    fold = np.asarray([fold_of_patient[patient_of(v)] for v in dev])
    print(f"dev {len(dev)} volumes, {len(patients)} patients, "
          f"fold sizes {int((fold == 0).sum())}/{int((fold == 1).sum())}", flush=True)

    model, state = load_readout(args.checkpoint, len(columns), len(mask_indices), device)
    logits = predict(model, dev, volume_root=args.volume_root, mask_root=args.mask_root,
                     target_root=args.target_root, mask_indices=mask_indices, labels=len(columns),
                     batch=args.batch, workers=args.workers, device=device, want_cells=False)["main"]
    print(f"logits {logits.shape}", flush=True)

    def identity(fit_x, fit_y, apply_x):
        return sigmoid(apply_x)

    def temperature(fit_x, fit_y, apply_x):
        return sigmoid(apply_x * fit_affine(fit_x, fit_y, shift=False)[0])

    def platt(fit_x, fit_y, apply_x):
        scale, shift = fit_affine(fit_x, fit_y, shift=True)
        return sigmoid(apply_x * scale + shift)

    def cross_fitted(transform) -> dict:
        probability = np.zeros_like(logits)
        for held_out in (0, 1):
            fit_mask = fold != held_out
            for index in range(len(columns)):
                probability[fold == held_out, index] = transform(
                    logits[fit_mask, index], target[fit_mask, index], logits[fold == held_out, index])
        odds_logit = np.log(np.clip(probability, 1e-7, 1 - 1e-7) / np.clip(1 - probability, 1e-7, 1 - 1e-7))
        return {"brier_micro": float(np.mean((probability - target) ** 2)),
                "macro_auroc": macro_auroc(odds_logit, target),
                "predicted_positive_per_case": float((probability >= 0.5).sum(1).mean())}

    results = {}
    for name, transform in (("uncalibrated", identity), ("temperature", temperature), ("platt", platt)):
        results[name] = cross_fitted(transform)
        print(f"{name:14s} " + "  ".join(f"{k} {v:.6f}" for k, v in results[name].items()), flush=True)
    chosen = min(("temperature", "platt"), key=lambda k: results[k]["brier_micro"])
    if results[chosen]["brier_micro"] > BRIER_GATE:
        print(f"WARNING: cross-fitted Brier {results[chosen]['brier_micro']:.6f} is above the {BRIER_GATE} gate",
              flush=True)

    parameters = {}
    for index, column in enumerate(columns):
        scale, shift = fit_affine(logits[:, index], target[:, index], shift=(chosen == "platt"))
        parameters[column] = {"scale": scale, "shift": shift}

    calibrator = {
        "schema_version": "d5-calibrator/1.0", "method": chosen, "fitted_on": "development split, all volumes",
        "reported_numbers_are": "two-fold patient-disjoint cross-fitted on dev", "fold_seed": args.fold_seed,
        "labels": columns, "parameters": parameters,
        "source_checkpoints": [{"checkpoint": str(args.checkpoint), "sha256": file_sha256(args.checkpoint),
                                "epoch": int(state.get("epoch", -1))}],
    }
    metrics = {"n_dev_volumes": len(dev), "n_dev_patients": len(patients),
               "fold_sizes": [int((fold == 0).sum()), int((fold == 1).sum())], "brier_gate": BRIER_GATE,
               "cross_fitted": results, "chosen_method": chosen, "duration_seconds": time.time() - started}
    for destination, payload in ((args.calibrator_output, calibrator),
                                 (args.output or args.calibrator_output.with_name("calibration_metrics.json"),
                                  metrics)):
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n")
        os.replace(temporary, destination)
    print(f"chosen: {chosen}", flush=True)


if __name__ == "__main__":
    main()
