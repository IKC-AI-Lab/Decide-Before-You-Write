"""ECC's decisions when EDM is off: a linear probe on the frozen vanilla encoder's tokens (module ablation).

EDM (stages 07-12) is one module, so the rows without it take their 18 global decisions from the vanilla 3D encoder of
the base (`src.ablation.vanilla extract`): per finding an L2 logistic regression on the mean token, fitted on the train
volumes against the dataset labels. Per finding a Platt calibrator and an F1 operating point are then fitted on dev
(the rule stage 11 uses for the EDM thresholds), and 18 global records per volume are written for train, dev and valid
(no region records) -> <out>/<split>/<volume>.jsonl + manifest.json, for the volumes that have CT-only evidence
(train: REFINED/train), so every ablation row covers the same volumes.

    python -m src.ablation.vanilla_head --features <dir from src.ablation.vanilla extract> --out <records root>

Stage 20 uses the records as ECC's decisions (override filter, completion, consensus edit) in the rows without EDM.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from src.common import paths
from src.common.reports import read_volume_list
from src.edm.calibration import fit_affine, sigmoid
from src.edm.export_evidence import SCHEMA_VERSION, best_threshold, patient_or_volume
from src.edm.encoder.model import load_label_table

PRODUCER = "linear probe on the vanilla 3D encoder"


def mean_tokens(features: Path, split: str, volumes: list[str]) -> np.ndarray:
    """(volumes, 512) mean of the frozen vanilla encoder tokens."""
    return np.stack([torch.load(features / split / f"{v}.nii.gz.pt", map_location="cpu", weights_only=True)
                     ["a_vis_seq"].float().mean(0).numpy() for v in volumes])


def fit_probe(x: np.ndarray, y: np.ndarray):
    """Per-finding L2 logistic regression on standardised features -> logits(x)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    models = [LogisticRegression(C=1.0, max_iter=2000).fit(z, y[:, j]) if 0 < y[:, j].sum() < len(y) else None
              for j in range(y.shape[1])]
    prior = np.log((y.mean(0) + 1e-6) / (1 - y.mean(0) + 1e-6))

    def logits(features: np.ndarray) -> np.ndarray:
        z = scaler.transform(features)
        return np.stack([m.decision_function(z) if m is not None else np.full(len(z), prior[j])
                         for j, m in enumerate(models)], axis=1)
    return logits


def split_volumes(split: str) -> list[str]:
    """Volumes of the split that carry the reported system's evidence."""
    records = paths.REFINED / "train" if split == "train" else paths.CT_REFINED / split
    names = [v.removesuffix(".nii.gz") for v in read_volume_list(paths.SPLITS / f"{split}_volumes.txt")]
    return [v for v in names if (records / f"{v}.jsonl").is_file()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="records root; <out>/<split>/ per split")
    parser.add_argument("--features", type=Path, required=True, help="frozen vanilla encoder tokens, <dir>/<split>/")
    parser.add_argument("--run-id", default="vanilla_head")
    args = parser.parse_args()

    labels, columns = load_label_table(paths.label_csv("train"), paths.label_csv("valid"))
    manifest = json.loads((args.features / "train" / "manifest.json").read_text())
    provenance = {"producer": PRODUCER, "run_id": args.run_id, "checkpoint_sha256": manifest["checkpoint_sha256"],
                  "source_modality": "ct_image"}
    train = split_volumes("train")
    probe = fit_probe(mean_tokens(args.features, "train", train), labels.loc[train, columns].to_numpy(dtype=np.float64))
    print(f"probe fitted on {len(train)} train volumes", flush=True)

    dev = split_volumes("dev")
    dev_logits = probe(mean_tokens(args.features, "dev", dev))
    dev_truth = labels.loc[dev, columns].to_numpy(dtype=np.float64)
    calibrator, thresholds = {}, {}
    for j, column in enumerate(columns):
        scale, shift = fit_affine(dev_logits[:, j], dev_truth[:, j], shift=True)
        calibrator[column] = {"scale": scale, "shift": shift}
        thresholds[column] = best_threshold(sigmoid(dev_logits[:, j] * scale + shift), dev_truth[:, j])
    print(f"calibrator and thresholds fitted on {len(dev)} dev volumes", flush=True)

    for split in ("train", "dev", "valid"):
        volumes = split_volumes(split)
        logits = dev_logits if split == "dev" else probe(mean_tokens(args.features, split, volumes))
        out = args.out / split
        out.mkdir(parents=True, exist_ok=True)
        present = 0
        for volume, row in zip(volumes, logits):
            records = []
            for j, column in enumerate(columns):
                c = calibrator[column]
                probability = float(sigmoid(row[j] * c["scale"] + c["shift"]))
                state = "present" if probability >= thresholds[column] else "absent"
                present += state == "present"
                records.append({"schema_version": SCHEMA_VERSION, "volume_id": volume,
                                "patient_id": patient_or_volume(volume), "finding": column, "anatomy": None,
                                "state": state, "probability": float(sigmoid(row[j])),
                                "calibrated_probability": probability, "uncertainty": 0.0,
                                "spatial_reference": None, "provenance": provenance})
            temporary = out / f"{volume}.jsonl.tmp"
            temporary.write_text("".join(json.dumps(r) + "\n" for r in records))
            os.replace(temporary, out / f"{volume}.jsonl")
        (out / "manifest.json").write_text(json.dumps({
            "schema_version": "vanilla-head-evidence/1.0", "state": "complete", "run_id": args.run_id, "split": split,
            "producer": PRODUCER, "encoder_features": str(args.features), "volumes_written": len(volumes),
            "records_per_volume": len(columns), "global_findings": len(columns),
            "global_thresholds": thresholds, "global_calibrator": calibrator, "region_published_pairs": [],
            "fitted_on": f"dev ({len(dev)} volumes, dataset labels)",
            "present_per_volume": present / max(len(volumes), 1)}, indent=2) + "\n")
        print(f"{split}: {len(volumes)} volumes, {present / max(len(volumes), 1):.2f} present findings per volume "
              f"-> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
