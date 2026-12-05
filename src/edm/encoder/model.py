"""Shared 3D encoder (MONAI SegResEncoder) with a global 18-finding head, and the label table helpers."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from monai.networks.nets.segresnet_ds import SegResEncoder


def stem(value: str) -> str:
    """Volume id without directory and `.nii.gz` suffix."""
    name = Path(str(value).strip()).name
    return name[:-7] if name.endswith(".nii.gz") else name


def build_encoder() -> SegResEncoder:
    """Five stages: 192x192x96/32ch down to 12x12x6/512ch."""
    return SegResEncoder(spatial_dims=3, in_channels=1, init_filters=32, blocks_down=[1, 2, 2, 4, 4])


class EncoderModel(nn.Module):
    def __init__(self, labels: int) -> None:
        super().__init__()
        self.encoder = build_encoder()
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Dropout(0.2), nn.Linear(512, labels))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(value)[4].mean((2, 3, 4)))


def load_label_table(train_csv: Path, valid_csv: Path) -> tuple[pd.DataFrame, list[str]]:
    """CT-RATE finding labels indexed by volume stem, and the ordered finding columns.

    The valid file only supplies rows for lookup; which volumes train or evaluate comes from the split lists.
    """
    labels = pd.concat([pd.read_csv(train_csv), pd.read_csv(valid_csv)], ignore_index=True)
    labels["stem"] = labels["VolumeName"].map(stem)
    labels = labels.drop_duplicates("stem").set_index("stem")
    return labels, [column for column in labels.columns if column != "VolumeName"]
