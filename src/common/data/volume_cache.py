"""Resample every split volume to 192x192x96 float16 and store it as .npy.

Input: split lists (SPLITS) and the preprocessed CT folders. HU is clipped to
[-1000, 1000] and divided by 1000, then resized with scipy zoom (order 1).
Output (VOLUME_CACHE): `<volume>.npy`, existing files are skipped.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

from src.common import paths
from src.common.reports import read_volume_list

TARGET_SHAPE = (192, 192, 96)


def stem(value: str) -> str:
    return Path(value.strip()).name.removesuffix(".nii.gz")


def source_index(dataset_root: Path) -> dict[str, Path]:
    return {stem(p.name): p for folder in ("train_preprocessed", "valid_preprocessed")
            for p in (dataset_root / folder).rglob("*.nii.gz")}


def to_cache(array: np.ndarray) -> np.ndarray:
    """HU array of a preprocessed volume -> the 192x192x96 float16 cache tensor."""
    array = np.clip(np.asarray(array, dtype=np.float32), -1000.0, 1000.0) / 1000.0
    factors = [target / current for target, current in zip(TARGET_SHAPE, array.shape)]
    return zoom(array, factors, order=1).astype(np.float16)


def resample(source: Path) -> np.ndarray:
    if paths.DATASET == "ctrg":  # 8-bit windowed slices in (z, y, x): back to approximate HU and the cache axes
        from src.common.data.ctrg import load_hu
        return to_cache(load_hu(source))
    return to_cache(np.asanyarray(nib.load(str(source)).dataobj))


def convert(task: tuple[str, str]) -> tuple[str, str]:
    source, output_text = task
    output = Path(output_text)
    if output.is_file():
        return output.stem, "existing"
    temporary = output.with_suffix(".npy.tmp")
    try:
        array = resample(Path(source))
        if array.shape != TARGET_SHAPE or not np.isfinite(array).all():
            raise ValueError(f"invalid output tensor: shape={array.shape}")
        with temporary.open("wb") as handle:
            np.save(handle, array, allow_pickle=False)
        os.replace(temporary, output)
        return output.stem, "written"
    except Exception as error:
        temporary.unlink(missing_ok=True)
        return output.stem, f"failed: {error!r}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=None, help="default: CTERG_DATA_ROOT")
    parser.add_argument("--split-root", type=Path, default=paths.SPLITS)
    parser.add_argument("--output-root", type=Path, default=paths.VOLUME_CACHE)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--volumes", nargs="*", help="build only these volume ids (testing)")
    args = parser.parse_args()
    dataset_root = args.dataset_root or paths.data_root()
    if args.volumes:
        requested = sorted({stem(v) for v in args.volumes})
    else:
        requested = sorted({stem(v) for split in ("train", "dev", "valid")
                            for v in read_volume_list(args.split_root / f"{split}_volumes.txt")})
    index = source_index(dataset_root)
    missing = sorted(set(requested) - set(index))
    if missing:
        raise FileNotFoundError(f"{len(missing)} source volumes missing, e.g. {missing[:3]}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    tasks = [(str(index[v]), str(args.output_root / f"{v}.npy")) for v in requested]
    counts = {"written": 0, "existing": 0, "failed": 0}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for position, (name, state) in enumerate(pool.map(convert, tasks, chunksize=1), 1):
            counts[state.split(":")[0]] += 1
            if state.startswith("failed"):
                print(name, state, flush=True)
            if position % 500 == 0 or position == len(tasks):
                print(f"{position}/{len(tasks)} {counts}", flush=True)
    if counts["failed"]:
        raise SystemExit(f"{counts['failed']} volumes failed")


if __name__ == "__main__":
    main()
