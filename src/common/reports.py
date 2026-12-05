"""RadGenome report text and volume naming shared by every stage."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Sequence

import pandas as pd


def patient_of(volume_id: str) -> str:
    found = re.match(r"(train|valid)_(\d+)", volume_id)
    if not found:
        raise ValueError(f"cannot read a patient id out of {volume_id!r}")
    return f"{found.group(1)}_{found.group(2)}"


def load_reports(reports_csv: Path, volumes: Sequence[str]) -> Dict[str, str]:
    """Full reports for the given volumes, keyed without the .nii.gz suffix.

    RadGenome's region report file carries one row per anatomy sentence plus
    rows with an empty anatomy that hold the whole report. Only the latter are
    the generation target.
    """
    frame = pd.read_csv(reports_csv)
    whole = frame[frame["Anatomy"].isna() | (frame["Anatomy"] == "")]
    wanted = {volume + ".nii.gz" for volume in volumes}
    whole = whole[whole["Volumename"].astype(str).str.strip().isin(wanted)]
    text: Dict[str, str] = {}
    for name, group in whole.groupby("Volumename"):
        key = str(name).strip().removesuffix(".nii.gz")
        text[key] = " ".join(str(s).strip() for s in group["Sentence"])
    missing = set(volumes) - set(text)
    if missing:
        raise ValueError(f"{len(missing)} volumes have no whole report, e.g. {sorted(missing)[:3]}")
    return text


def read_volume_list(path: Path) -> list[str]:
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


# Reg2RG's reference text (`GT_combined_report`): top-level region sentences in this
# alphabetical order, 'others' excluded. 'trachea and bronchie' is RadGenome's spelling.
REGION_ORDER = ['abdomen', 'bone', 'breast', 'esophagus', 'heart', 'lung',
                'mediastinum', 'pleura', 'thyroid', 'trachea and bronchie']

# Train volumes without any top-level region row; they cannot have a region-combined target.
NO_REGION_ROWS = ("train_10759_b_1", "train_7778_b_1")


def _normalise(text: str) -> str:
    return " ".join(str(text).split())


def load_region_combined(reports_csv: Path, volumes: Sequence[str]) -> Dict[str, str]:
    """Region-combined reference text for volumes given without the .nii.gz suffix."""
    frame = pd.read_csv(reports_csv)
    anatomy = frame["Anatomy"].fillna("").astype(str).str.strip()
    rows = frame[(anatomy != "") & ~anatomy.str.contains("/", regex=False)].copy()
    rows["Anatomy"] = anatomy[rows.index]
    rows = rows[rows["Anatomy"].isin(REGION_ORDER)]
    rows["Volumename"] = rows["Volumename"].astype(str).str.strip()
    rows = rows[rows["Volumename"].isin({volume + ".nii.gz" for volume in volumes})]

    per_volume: Dict[str, Dict[str, list]] = {}
    for name, region, sentence in zip(rows["Volumename"], rows["Anatomy"], rows["Sentence"]):
        per_volume.setdefault(name.removesuffix(".nii.gz"), {}).setdefault(region, []).append(
            _normalise(sentence) if isinstance(sentence, str) else "")

    text: Dict[str, str] = {}
    for key, regions in per_volume.items():
        parts = [_normalise(" ".join(regions[r])) for r in REGION_ORDER if r in regions]
        combined = " ".join(part for part in parts if part)
        if combined:
            text[key] = combined
    missing = set(volumes) - set(text)
    if missing:
        raise ValueError(f"{len(missing)} volumes have no region report rows, e.g. {sorted(missing)[:3]}")
    return text
