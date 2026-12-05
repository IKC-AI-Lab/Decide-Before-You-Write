"""Scope scans that feed the anatomy inventory.

candidates: list the RadGenome anatomy masks (210) with a coarse category.
scan:       read every train anatomy mask once and store per-mask integrity facts
            (readable, binary, finite affine, non-empty) as one parquet part per volume.
summarize:  aggregate the parts to per-anatomy rates (mask_quality_train.csv).
Only train masks are scanned: the inventory selects tiers on train alone.
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from src.common import paths

CANDIDATES = paths.SCOPE / "anatomy_candidates.csv"
QUALITY_DIR = paths.SCOPE / "mask_quality"
QUALITY_CSV = paths.SCOPE / "mask_quality_train.csv"
EXPECTED_MASKS = 210

PATHOLOGY_TERMS = {
    "kidney cyst", "kidney tumor", "left kidney cyst", "right kidney cyst",
    "liver tumor", "lung effusion", "lung nodule", "lung tumor",
    "pancreas tumor", "pulmonary embolism",
}
VESSEL_TERMS = ("artery", "aorta", "vein", "vena", "trunk", "vessel")


def strip_nii(name: str) -> str:
    return name[:-7] if name.endswith(".nii.gz") else Path(name).stem


def train_mask_root(dataset_root: Path) -> Path:
    return dataset_root / "anatomy_mask" / "train_anatomy_mask"


def category(name: str) -> str:
    """Coarse anatomy class; only 'pathology' changes the routing tier downstream."""
    if name in PATHOLOGY_TERMS or any(x in name for x in ("tumor", "nodule", "effusion", "embolism", "cyst")):
        return "pathology"
    if any(x in name for x in VESSEL_TERMS):
        return "vessel"
    if any(x in name for x in ("vertebra", "rib", "clavicle", "scapula", "sternum", "femur", "humerus", "mandible", "bone")):
        return "bone"
    if any(x in name for x in ("trachea", "bronch", "larynx", "cricopharyngeal")):
        return "airway"
    if name.startswith(("left ", "right ")):
        return "paired_anatomy"
    if any(x in name for x in ("heart", "myocard", "atrium", "ventricle", "auricle")):
        return "cardiac"
    if any(x in name for x in ("liver", "kidney", "spleen", "pancreas", "adrenal", "gallbladder", "stomach",
                               "bowel", "colon", "rectum", "prostate")):
        return "abdominal_organ"
    if name == "caudate lobe" or "segment of liver" in name or "lobe of liver" in name:
        return "abdominal_organ"
    if any(x in name for x in ("lung", "pleura")):
        return "thoracic"
    return "other_anatomy"


def write_candidates(dataset_root: Path, output: Path = CANDIDATES) -> list[str]:
    sample = next(p for p in sorted(train_mask_root(dataset_root).iterdir()) if p.is_dir())
    names = sorted(strip_nii(p.name) for p in sample.glob("*.nii.gz"))
    if len(names) != EXPECTED_MASKS:
        raise RuntimeError(f"expected {EXPECTED_MASKS} masks, found {len(names)}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["anatomy", "category"])
        writer.writerows((name, category(name)) for name in names)
    return names


def read_candidates(path: Path = CANDIDATES) -> list[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        return [row["anatomy"] for row in csv.DictReader(handle)]


def mask_facts(path: Path, anatomy: str) -> dict:
    row = {"anatomy": anatomy, "file_present": path.exists(), "read_ok": False, "nonzero_voxels": 0,
           "affine_finite": False, "binary_values": False}
    if not row["file_present"]:
        return row
    try:
        image = nib.load(path)
        affine = np.asarray(image.affine, dtype=np.float64)
        data = np.asanyarray(image.dataobj)
        row.update(read_ok=True, affine_finite=bool(np.isfinite(affine).all()),
                   nonzero_voxels=int((data != 0).sum()),
                   binary_values=bool(np.all((data == 0) | (data == 1))))
    except Exception:
        pass
    return row


def scan_volume(task: tuple[str, list[str], str]) -> str:
    volume_dir_text, anatomies, output_text = task
    volume_dir, output = Path(volume_dir_text), Path(output_text)
    frame = pd.DataFrame([mask_facts(volume_dir / f"{a}.nii.gz", a) for a in anatomies])
    frame["volume"] = volume_dir.name.removeprefix("seg_")
    temporary = output.with_suffix(".parquet.tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    os.replace(temporary, output)
    return volume_dir.name


def scan(dataset_root: Path, candidates: Path, output_root: Path, workers: int, max_volumes: int | None) -> None:
    anatomies = read_candidates(candidates)
    parts = output_root / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    pending = [(str(d), anatomies, str(parts / f"{d.name}.parquet"))
               for d in sorted(p for p in train_mask_root(dataset_root).iterdir() if p.is_dir())
               if not (parts / f"{d.name}.parquet").exists()]
    if max_volumes is not None:
        pending = pending[:max_volumes]
    started = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(scan_volume, task) for task in pending]
        for done, future in enumerate(as_completed(futures), 1):
            future.result()
            if done % 500 == 0 or done == len(futures):
                print(f"scanned {done}/{len(futures)} volumes, {time.time() - started:.0f}s", flush=True)


def summarize(parts_root: Path, candidates: Path, output: Path) -> pd.DataFrame:
    files = sorted((parts_root / "parts").glob("*.parquet"))
    if not files:
        raise RuntimeError(f"no scan parts under {parts_root}")
    frame = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    rows = []
    for anatomy, group in frame.groupby("anatomy", sort=True):
        readable = group.read_ok.fillna(False)
        valid = group.loc[readable]
        rows.append({
            "anatomy": anatomy,
            "expected_volumes": len(group),
            "readable": int(readable.sum()),
            "nonempty_rate": float((valid.nonzero_voxels.fillna(0) > 0).mean()) if len(valid) else np.nan,
            "binary_rate": float(valid.binary_values.fillna(False).mean()) if len(valid) else np.nan,
            "finite_affine_rate": float(valid.affine_finite.fillna(False).mean()) if len(valid) else np.nan,
        })
    summary = pd.DataFrame(rows)
    if set(summary.anatomy) != set(read_candidates(candidates)):
        raise RuntimeError("scanned anatomies differ from the candidate list")
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output, index=False)
    print(f"{len(files)} volumes, {int((summary.expected_volumes - summary.readable).sum())} unreadable masks -> {output}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("candidates", "scan"):
        p = sub.add_parser(name)
        p.add_argument("--dataset-root", type=Path, default=None, help="default: CTERG_DATA_ROOT")
        p.add_argument("--candidates", type=Path, default=CANDIDATES)
    sub.choices["scan"].add_argument("--output-root", type=Path, default=QUALITY_DIR)
    sub.choices["scan"].add_argument("--workers", type=int, default=32)
    sub.choices["scan"].add_argument("--max-volumes", type=int)
    p = sub.add_parser("summarize")
    p.add_argument("--input-root", type=Path, default=QUALITY_DIR)
    p.add_argument("--candidates", type=Path, default=CANDIDATES)
    p.add_argument("--output", type=Path, default=QUALITY_CSV)
    args = parser.parse_args()
    if args.command == "candidates":
        names = write_candidates(args.dataset_root or paths.data_root(), args.candidates)
        print(f"{len(names)} candidates -> {args.candidates}")
    elif args.command == "scan":
        scan(args.dataset_root or paths.data_root(), args.candidates, args.output_root, args.workers, args.max_volumes)
    else:
        summarize(args.input_root, args.candidates, args.output)


if __name__ == "__main__":
    main()
