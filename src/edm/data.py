"""Datasets and split helpers shared by the region-token encoder, the anatomy readout, calibration and evidence
export."""
from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import shift as spatial_shift
from torch.utils.data import Dataset

from src.common.reports import patient_of
from src.common.data.intensity import exported_window
from src.edm.encoder.model import stem

UNKNOWN = -1


def different_patient_mapping(volumes: list[str], seed: int) -> list[str]:
    """Pair each volume with a volume of another patient (deterministic derangement over patients)."""
    indices = list(range(len(volumes)))
    patients = [patient_of(value) for value in volumes]
    generator = random.Random(seed)
    for _ in range(10000):
        generator.shuffle(indices)
        if all(patients[index] != patients[mapped] for index, mapped in enumerate(indices)):
            return [volumes[mapped] for mapped in indices]
    raise RuntimeError("Unable to construct a deterministic different-patient derangement")


def read_inventory(path: Path) -> tuple[list[int], list[str]]:
    """Indices (into the 210-row inventory / mask channels) and names of the 195 primary anatomies."""
    inventory = list(csv.DictReader(path.open()))
    indices = [i for i, row in enumerate(inventory) if row["d2_routing_tier"] in {"core", "expanded"}]
    if len(inventory) != 210 or len(indices) != 195:
        raise RuntimeError("expected 210 inventory rows and 195 primary anatomies")
    return indices, [inventory[i]["anatomy"] for i in indices]


class RegionDataset(Dataset):
    """Region-token encoder: volume, its 10 coarse region masks (.npz: masks, available) and the 18 global targets."""

    def __init__(self, volumes: list[str], targets: np.ndarray, volume_root: Path, mask_root: Path,
                 augment: bool) -> None:
        self.volumes, self.targets, self.volume_root, self.mask_root, self.augment = (
            volumes, targets, volume_root, mask_root, augment)

    def __len__(self) -> int:
        return len(self.volumes)

    def __getitem__(self, index: int):
        array = np.load(self.volume_root / f"{self.volumes[index]}.npy", allow_pickle=False).astype(np.float32)
        with np.load(self.mask_root / f"{self.volumes[index]}.npz", allow_pickle=False) as archive:
            masks = archive["masks"].astype(np.float32)
            available = archive["available"].astype(np.float32)
        if self.augment:
            shift = np.random.randint(-6, 7)
            if shift:
                array = np.roll(array, shift, axis=2)
                # Masks live on the 6-deep grid: 96 voxels / 6 = 16 per cell.
                masks = spatial_shift(masks, (0, 0, 0, shift / 16), order=1, mode="nearest", prefilter=False)
            if np.random.random() < 0.5:  # left-right mirror, applied to volume and masks alike
                array = array[::-1].copy()
                masks = masks[:, ::-1].copy()
            array = exported_window(array)   # 8-bit lung-window export
        return (torch.from_numpy(array[None]), torch.from_numpy(masks),
                torch.from_numpy(available), torch.from_numpy(self.targets[index]))


def primary_masks(masks: np.ndarray, mask_indices: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """The primary-anatomy channels of a 210-channel cache and their availability (any occupancy)."""
    masks = masks[mask_indices].astype(np.float32)
    return masks, np.any(masks > 0, axis=(1, 2, 3)).astype(np.float32)


class RegionSupervisedDataset(Dataset):
    """Anatomy readout: volume, the 195 primary-anatomy fine masks, optionally another patient's masks, and the
    (anatomy x finding) cell targets (UNKNOWN where the VQA says nothing). No augmentation: a mirror would swap
    left and right anatomy channels."""

    def __init__(self, volumes: list[str], volume_targets: np.ndarray, volume_root: Path, mask_root: Path,
                 target_root: Path, mask_indices: list[int], labels: int, wrong_masks: bool = True) -> None:
        self.volumes, self.volume_targets = volumes, volume_targets
        self.volume_root, self.mask_root, self.target_root = volume_root, mask_root, target_root
        self.mask_indices, self.labels = mask_indices, labels
        self.wrong = different_patient_mapping(volumes, seed=2903) if wrong_masks else None

    def __len__(self) -> int:
        return len(self.volumes)

    def _masks(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        with np.load(self.mask_root / f"{name}.npz", allow_pickle=False) as archive:
            return primary_masks(archive["masks"], self.mask_indices)

    def _cells(self, name: str) -> np.ndarray:
        cells = np.full((len(self.mask_indices), self.labels), UNKNOWN, dtype=np.int8)
        path = self.target_root / f"{name}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as archive:
                channel = archive["channel"].astype(np.int64)
                finding = archive["finding"].astype(np.int64)
                status = archive["status"].astype(np.int8)
            keep = channel < len(self.mask_indices)
            cells[channel[keep], finding[keep]] = status[keep]
        return cells

    def __getitem__(self, index: int):
        """(value, masks, available, wrong_masks, wrong_available, target, cells); the wrong_* entries are
        omitted when the dataset was built without them."""
        name = self.volumes[index]
        array = np.load(self.volume_root / f"{name}.npy", allow_pickle=False).astype(np.float32)
        masks, available = self._masks(name)
        item = [torch.from_numpy(array[None]), torch.from_numpy(masks), torch.from_numpy(available)]
        if self.wrong is not None:
            wrong_masks, wrong_available = self._masks(self.wrong[index])
            item += [torch.from_numpy(wrong_masks), torch.from_numpy(wrong_available)]
        item += [torch.from_numpy(self.volume_targets[index]), torch.from_numpy(self._cells(name).astype(np.float32))]
        return tuple(item)


def usable_volumes(names_file: Path, labels, volume_root: Path, mask_root: Path,
                   target_root: Path | None = None) -> list[str]:
    """Volumes of a split list that have a label row, a cached volume, masks and (optionally) cell targets."""
    names = [stem(value) for value in names_file.read_text().splitlines()]
    return [v for v in names if v in labels.index
            and (volume_root / f"{v}.npy").is_file() and (mask_root / f"{v}.npz").is_file()
            and (target_root is None or (target_root / f"{v}.npz").is_file())]
