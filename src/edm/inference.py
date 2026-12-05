"""Run a trained anatomy readout checkpoint over a list of volumes (used by calibration and evidence export)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.edm.data import RegionSupervisedDataset
from src.edm.models import RegionSupervisedModel


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_readout(checkpoint: Path, labels: int, regions: int, device: torch.device,
             encoder_stage: int = 3, top_k: int = 4) -> tuple[RegionSupervisedModel, dict]:
    """The checkpoint carries the frozen region-token encoder weights too, so no separate region-token encoder file is
    needed."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = RegionSupervisedModel(labels, regions, encoder_stage=encoder_stage, top_k=top_k)
    model.load_state_dict(state["model"], strict=True)
    return model.eval().to(device), state


def run_batch(model: RegionSupervisedModel, value: torch.Tensor, masks: torch.Tensor, available: torch.Tensor,
              device: torch.device) -> dict[str, torch.Tensor]:
    """One forward pass (bfloat16): `main` global logits, `cells` (batch, regions, labels) logits."""
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        return model(value.to(device), masks.to(device), available.to(device))


def predict(model: RegionSupervisedModel, names: list[str], *, volume_root: Path, mask_root: Path,
            target_root: Path, mask_indices: list[int], labels: int, batch: int, workers: int,
            device: torch.device, want_cells: bool) -> dict[str, np.ndarray]:
    """Global logits `main` (N, labels); with `want_cells` also cell logits (N, regions, labels), anatomy
    availability (N, regions) and the cell targets (N, regions, labels, -1 = unknown)."""
    dataset = RegionSupervisedDataset(names, np.zeros((len(names), labels), np.float32), volume_root, mask_root,
                                      target_root, mask_indices, labels, wrong_masks=False)
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True)
    collected: dict[str, list[np.ndarray]] = {"main": [], "cells": [], "available": [], "cell_targets": []}
    for value, masks, available, _, cell_target in loader:
        output = run_batch(model, value, masks, available, device)
        collected["main"].append(output["main"].float().cpu().numpy())
        if want_cells:
            collected["cells"].append(output["cells"].float().cpu().numpy())
            collected["available"].append(available.numpy())
            collected["cell_targets"].append(cell_target.numpy())
    return {key: np.concatenate(value) for key, value in collected.items() if value}
