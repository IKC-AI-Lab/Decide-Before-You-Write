"""Patient-disjoint train/dev/valid volume lists and the calibration-validation sample.

Inputs: RadGenome region report CSVs and the preprocessed CT folders.
Outputs (SPLITS): {train,dev,valid}_volumes.txt and train_calibration_validation_1200.txt,
one `<volume>.nii.gz` per line.
"""
from __future__ import annotations

import argparse
import os
import random
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from src.common import paths

VOLUME_PATTERN = re.compile(r"^(?P<split>train|valid|validation)_(?P<patient>\d+)_[a-z]+_\d+\.nii\.gz$")
CALIBRATION_VALIDATION = 1200


def patient_id(volume_name: str) -> str:
    match = VOLUME_PATTERN.match(volume_name)
    if not match:
        raise ValueError(f"Unrecognized volume name: {volume_name}")
    cohort = "valid" if match.group("split") == "validation" else match.group("split")
    return f"{cohort}:{match.group('patient')}"


def full_report_volumes(csv_path: Path) -> list[str]:
    """Volumes that have a whole-report row (empty Anatomy cell)."""
    frame = pd.read_csv(csv_path)
    anatomy = frame["Anatomy"]
    frame = frame[anatomy.isna() | (anatomy.astype(str).str.strip() == "")]
    volumes = frame["Volumename"].astype(str).str.strip().tolist()
    if len(volumes) != len(set(volumes)):
        raise ValueError(f"Duplicate full-report volume rows in {csv_path}")
    return volumes


def image_volumes(root: Path) -> list[str]:
    return sorted(path.name for path in root.rglob("*.nii.gz"))


def write_lines(path: Path, values: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(f"{value}\n" for value in values), encoding="utf-8")
    os.replace(temporary, path)


def build_splits(data_root: Path, output_root: Path, dev_ratio: float = 0.05, seed: int = 42) -> dict[str, list[str]]:
    reports = data_root / "radgenome_files"
    eligible_train = sorted(set(full_report_volumes(reports / "train_region_report.csv"))
                            & set(image_volumes(data_root / "train_preprocessed")))
    eligible_valid = sorted(set(full_report_volumes(reports / "validation_region_report.csv"))
                            & set(image_volumes(data_root / "valid_preprocessed")))
    by_patient: dict[str, list[str]] = defaultdict(list)
    for volume in eligible_train:
        by_patient[patient_id(volume)].append(volume)

    patients = sorted(by_patient)
    random.Random(seed).shuffle(patients)
    dev_count = max(1, round(len(patients) * dev_ratio))
    dev_patients, train_patients = sorted(patients[:dev_count]), sorted(patients[dev_count:])
    train = sorted(v for p in train_patients for v in by_patient[p])
    dev = sorted(v for p in dev_patients for v in by_patient[p])

    valid_patients = {patient_id(v) for v in eligible_valid}
    if set(train_patients) & set(dev_patients) or valid_patients & set(by_patient):
        raise RuntimeError("Patient leakage detected across splits")

    splits = {"train": train, "dev": dev, "valid": eligible_valid}
    for name, volumes in splits.items():
        write_lines(output_root / f"{name}_volumes.txt", volumes)
        print(f"{name}: {len(volumes)} volumes")
    return splits


def build_calibration_validation(split_root: Path, count: int = CALIBRATION_VALIDATION, seed: int = 42) -> list[str]:
    """Patient-level sample of train volumes used only to report calibrator held-out Brier."""
    train = [l.strip() for l in (split_root / "train_volumes.txt").read_text().splitlines() if l.strip()]
    dev = [l.strip() for l in (split_root / "dev_volumes.txt").read_text().splitlines() if l.strip()]
    by_patient: dict[str, list[str]] = {}
    for volume in train:
        by_patient.setdefault(patient_id(volume), []).append(volume)
    patients = sorted(by_patient)
    random.Random(seed).shuffle(patients)
    chosen: list[str] = []
    for patient in patients:
        if len(chosen) >= count:
            break
        chosen.extend(by_patient[patient])
    chosen = sorted(chosen[:count])
    if {patient_id(v) for v in chosen} & {patient_id(v) for v in dev}:
        raise RuntimeError("calibration-validation sample shares patients with dev")
    write_lines(split_root / f"train_calibration_validation_{count}.txt", chosen)
    print(f"calibration_validation: {len(chosen)} volumes")
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=None, help="default: CTERG_DATA_ROOT")
    parser.add_argument("--output-root", type=Path, default=paths.SPLITS)
    parser.add_argument("--dev-ratio", type=float, default=float(paths.dataset_setting("dev_ratio", 0.05)),
                        help="share of train patients carved out as dev (config: dev_ratio)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_splits(args.dataset_root or paths.data_root(), args.output_root, args.dev_ratio, args.seed)
    build_calibration_validation(args.output_root, CALIBRATION_VALIDATION, args.seed)


if __name__ == "__main__":
    main()
