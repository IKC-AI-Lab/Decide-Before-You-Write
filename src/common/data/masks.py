"""Pooled anatomy mask caches used by the region heads.

fine:   210 RadGenome anatomy masks (inventory order) average-pooled to 24x24x12 -> FINE_MASKS
coarse: 10 top-level region masks resized (scipy zoom) to 12x12x6               -> COARSE_MASKS
Both write `<volume>.npz` with float16 `masks` (channels, H, W, D) and bool `available`;
a missing mask is an all-zero channel with available=False. Existing files are skipped.
Fine pooling runs on the GPU (shards round-robin over the visible cards) or on the CPU.
"""
from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

from src.common import paths
from src.common.reports import read_volume_list

FINE_DHW = (12, 24, 24)
COARSE_HWD = (12, 12, 6)
REGIONS = ("abdomen", "bone", "breast", "esophagus", "heart", "lung",
           "mediastinum", "pleura", "thyroid", "trachea and bronchie")


def anatomy_names(inventory: Path) -> list[str]:
    """The 210 anatomy names in inventory (= mask channel) order."""
    with inventory.open() as handle:
        names = [row["anatomy"] for row in csv.DictReader(handle)]
    if len(names) != 210 or len(set(names)) != 210:
        raise RuntimeError("expected 210 unique anatomy classes")
    return names


def requested_volumes(split_root: Path) -> list[str]:
    return sorted({v.removesuffix(".nii.gz") for split in ("train", "dev", "valid")
                   for v in read_volume_list(split_root / f"{split}_volumes.txt")})


def save_npz(output: Path, masks: np.ndarray, available: np.ndarray) -> None:
    temporary = output.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:  # a file object keeps numpy from appending its own suffix
        np.savez_compressed(stream, masks=masks, available=available)
    os.replace(temporary, output)


# ----- fine ---------------------------------------------------------------------------------

def fine_source(dataset_root: Path, volume: str) -> Path:
    family = "valid_anatomy_mask" if volume.startswith("valid_") else "train_anatomy_mask"
    return dataset_root / "anatomy_mask" / family / f"seg_{volume}"


def build_fine_volume(source: Path, names: list[str], device, class_batch: int, target_dhw=FINE_DHW):
    import torch
    import torch.nn.functional as F
    result = np.zeros((len(names), target_dhw[1], target_dhw[2], target_dhw[0]), dtype=np.float16)
    available = np.zeros(len(names), dtype=np.bool_)
    for begin in range(0, len(names), class_batch):
        arrays, indices, reference_shape = [], [], None
        for index in range(begin, min(begin + class_batch, len(names))):
            path = source / f"{names[index]}.nii.gz"
            if not path.is_file() or path.stat().st_size == 0:
                continue
            array = np.asanyarray(nib.load(str(path)).dataobj)
            if reference_shape is None:
                reference_shape = array.shape
            if array.shape != reference_shape:
                raise RuntimeError(f"inconsistent mask shapes in {source.name}")
            # (H, W, D) -> (D, H, W) for the pooling; the final transpose restores (H, W, D),
            # the axis order of the volume cache. Transposing (2, 1, 0) here would swap H and W.
            arrays.append(np.asarray(array > 0, dtype=np.float32).transpose(2, 0, 1))
            indices.append(index)
            available[index] = True
        if not arrays:
            continue
        tensor = torch.from_numpy(np.stack(arrays))[:, None].to(device, non_blocking=True)
        pooled = F.adaptive_avg_pool3d(tensor, output_size=target_dhw)
        result[np.asarray(indices)] = pooled[:, 0].clamp_(0, 1).to(torch.float16).cpu().numpy().transpose(0, 2, 3, 1)
    return result, available


def fine_shard(shard: int, num_shards: int, volumes: list[str], dataset_root: Path, names: list[str],
               output_root: Path, device_name: str, class_batch: int) -> None:
    import torch
    device = torch.device(device_name)
    selected = volumes[shard::num_shards]
    written = 0
    for position, volume in enumerate(selected, 1):
        output = output_root / f"{volume}.npz"
        if output.is_file():
            continue
        source = fine_source(dataset_root, volume)
        masks, available = build_fine_volume(source, names, device, class_batch)
        if not available.any() and source.is_dir():
            raise RuntimeError(f"{volume}: {source} exists but holds none of the {len(names)} masks")
        # A volume without any anatomy mask directory (one train case) is stored with every flag False.
        save_npz(output, masks, available)
        written += 1
        if position % 100 == 0 or position == len(selected):
            print(f"shard {shard}: {position}/{len(selected)} (written {written})", flush=True)


def visible_gpus() -> int:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        return len([p for p in visible.split(",") if p.strip()])
    import torch
    return torch.cuda.device_count()


def run_fine(args) -> None:
    dataset_root = args.dataset_root or paths.data_root()
    names = anatomy_names(args.inventory)
    volumes = args.volumes or requested_volumes(args.split_root)
    args.output_root.mkdir(parents=True, exist_ok=True)
    gpus = 0 if args.device == "cpu" else visible_gpus()
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    context = mp.get_context("spawn")
    processes = []
    for shard in range(args.num_shards):
        device_name = "cpu" if gpus == 0 else f"cuda:{shard % gpus}"
        processes.append(context.Process(target=fine_shard, args=(
            shard, args.num_shards, volumes, dataset_root, names, args.output_root, device_name, args.class_batch)))
        processes[-1].start()
    codes = [p.join() or p.exitcode for p in processes]
    if any(codes):
        raise SystemExit(f"fine mask shards failed: exit codes {codes}")


# ----- coarse -------------------------------------------------------------------------------

def build_coarse_volume(source_root: Path) -> tuple[np.ndarray, np.ndarray]:
    from scipy.ndimage import zoom
    masks, available = [], []
    for region in REGIONS:
        path = source_root / f"{region}.nii.gz"
        if not path.is_file() or path.stat().st_size == 0:
            masks.append(np.zeros(COARSE_HWD, dtype=np.float16))
            available.append(False)
            continue
        mask = np.asanyarray(nib.load(str(path)).dataobj) > 0
        factors = [target / current for target, current in zip(COARSE_HWD, mask.shape)]
        weights = zoom(mask.astype(np.float32), factors, order=1, prefilter=False)
        masks.append(np.clip(weights, 0, 1).astype(np.float16))
        available.append(True)
    return np.stack(masks), np.asarray(available)


def convert_coarse(task: tuple[str, str]) -> tuple[str, str]:
    source, output_text = task
    output = Path(output_text)
    if output.is_file():
        return output.stem, "existing"
    try:
        save_npz(output, *build_coarse_volume(Path(source)))
        return output.stem, "written"
    except Exception as error:
        output.with_suffix(".npz.tmp").unlink(missing_ok=True)
        return output.stem, f"failed: {error!r}"


def run_coarse(args) -> None:
    dataset_root = args.dataset_root or paths.data_root()
    volumes = args.volumes or requested_volumes(args.split_root)
    args.output_root.mkdir(parents=True, exist_ok=True)
    tasks = []
    for volume in volumes:
        family = "valid_region_mask" if volume.startswith("valid_") else "train_region_mask"
        tasks.append((str(dataset_root / family / f"seg_{volume}"), str(args.output_root / f"{volume}.npz")))
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for position, (name, state) in enumerate(pool.map(convert_coarse, tasks, chunksize=2), 1):
            if state.startswith("failed"):
                failed += 1
                print(name, state, flush=True)
            if position % 1000 == 0 or position == len(tasks):
                print(f"{position}/{len(tasks)}", flush=True)
    if failed:
        raise SystemExit(f"{failed} volumes failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="kind", required=True)
    for name in ("fine", "coarse"):
        p = sub.add_parser(name)
        p.add_argument("--dataset-root", type=Path, default=None, help="default: CTERG_DATA_ROOT")
        p.add_argument("--split-root", type=Path, default=paths.SPLITS)
        p.add_argument("--volumes", nargs="*", help="build only these volume ids (testing)")
    fine, coarse = sub.choices["fine"], sub.choices["coarse"]
    fine.add_argument("--inventory", type=Path, default=paths.ANATOMY_INVENTORY)
    fine.add_argument("--output-root", type=Path, default=paths.FINE_MASKS)
    fine.add_argument("--num-shards", type=int, default=24)
    fine.add_argument("--class-batch", type=int, default=2)
    fine.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    coarse.add_argument("--output-root", type=Path, default=paths.COARSE_MASKS)
    coarse.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    (run_fine if args.kind == "fine" else run_coarse)(args)


if __name__ == "__main__":
    main()
