"""Raw CT-RATE NIfTI -> the RadGenome-style preprocessed volume that `volume_cache` expects.

Same steps as RadGenome's preprocess_ctrate_{train,valid}.py: orient to LPS, crop to the foreground (stored values > 0),
rescale to HU (slope * value + intercept), resample to 1 x 1 x 3 mm (trilinear) with the DICOM spacings of the series.
Slope, intercept and spacings come from the CT-RATE metadata csv row of the volume; without a row, the NIfTI header
supplies the spacings and the stored values are taken as final (slope 1, intercept 0) unless given explicitly.
"""
from __future__ import annotations

import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional

TARGET_SPACING = (3.0, 1.0, 1.0)  # (z, x, y) mm


def metadata_row(csv_path: Path, volume_name: str) -> tuple[float, float, float, float] | None:
    """(slope, intercept, xy spacing, z spacing) of a volume from the CT-RATE metadata csv, or None."""
    frame = pd.read_csv(csv_path)
    row = frame[frame["VolumeName"] == volume_name]
    if row.empty:
        return None
    row = row.iloc[0]
    xy = float(re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(row["XYSpacing"]))[0])
    return float(row["RescaleSlope"]), float(row["RescaleIntercept"]), xy, float(row["ZSpacing"])


def header_spacing(path: Path) -> tuple[float, float]:
    """(xy, z) spacing in mm from the NIfTI header."""
    zooms = nib.load(str(path)).header.get_zooms()
    return float(zooms[0]), float(zooms[2])


def orient_and_crop(path: Path) -> np.ndarray:
    """LPS orientation and foreground crop, as in the preprocessing script (axes x, y, z)."""
    from monai.transforms import Compose, CropForegroundd, EnsureChannelFirstd, LoadImaged, Orientationd, ToTensord
    loader = Compose([LoadImaged(keys=["image"]), EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),
                      Orientationd(axcodes="LPS", keys=["image"]),
                      CropForegroundd(keys=["image"], source_key="image"), ToTensord(keys=["image"])])
    return loader({"image": str(path)})["image"][0].numpy()


def resample_to_spacing(array: np.ndarray, xy: float, z: float) -> np.ndarray:
    """Trilinear resize of an (x, y, z) HU array to 1 x 1 x 3 mm; the output keeps (x, y, z) order."""
    volume = torch.tensor(array.transpose(2, 0, 1))[None, None]          # (1, 1, z, x, y)
    current = (z, xy, xy)
    shape = [int(size * have / want) for size, have, want in zip(volume.shape[2:], current, TARGET_SPACING)]
    resized = functional.interpolate(volume, size=shape, mode="trilinear", align_corners=False)
    return resized[0, 0].numpy().transpose(1, 2, 0)


def preprocess(path: Path, metadata: Path | None = None, slope: float | None = None,
               intercept: float | None = None) -> np.ndarray:
    """HU array (x, y, z at 1 x 1 x 3 mm) of a raw CT-RATE NIfTI, ready for `volume_cache.to_cache`."""
    row = metadata_row(metadata, Path(path).name) if metadata else None
    if row is not None:
        scale, offset, xy, z = row
    else:
        xy, z = header_spacing(path)
        scale, offset = 1.0, 0.0
    scale = scale if slope is None else slope
    offset = offset if intercept is None else intercept
    return resample_to_spacing(scale * orient_and_crop(path) + offset, xy, z)
