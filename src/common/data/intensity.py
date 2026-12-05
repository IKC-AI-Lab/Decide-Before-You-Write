"""Exported-CT augmentation: simulate a volume that was exported as 8-bit slices in one display window.

Some datasets (CTRG-Chest-548K) ship 8-bit slices in a single lung window instead of HU: everything outside the
window saturates and the rest is quantised to 256 levels. Training the image modules with this transform (on cached
volumes, HU / 1000 in [-1, 1]) makes them see both kinds of input; it is part of the recipe on every dataset.
"""
from __future__ import annotations

import numpy as np

PROBABILITY = 0.5
LEVEL = (-650.0, -350.0)      # around the common lung window L -500 / W 1500
WIDTH = (1200.0, 1800.0)
LEVELS = 256


def exported_window(array: np.ndarray, rng=np.random) -> np.ndarray:
    """With probability PROBABILITY, clip the cached volume to a random lung window and quantise it to 256 levels."""
    if rng.random() >= PROBABILITY:
        return array
    level, width = rng.uniform(*LEVEL), rng.uniform(*WIDTH)
    low, high = (level - width / 2) / 1000.0, (level + width / 2) / 1000.0
    scaled = np.round((np.clip(array, low, high) - low) / (high - low) * (LEVELS - 1))
    return np.clip(low + scaled / (LEVELS - 1) * (high - low), -1.0, 1.0).astype(np.float32)
