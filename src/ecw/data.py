"""Writer dataset: image tokens + evidence tensors + verbalised-evidence text prefix + report ids.

Arms name what the writer prefix carries; every arm keeps the same shapes and only switches families off (see
`arm_flags`): `evidence` (the reported system) masks the 288 image tokens; `image` masks the evidence tokens and
empties the verbalised prefix (padded to the same length). The image features are loaded for every arm so the arms
differ only in the mask.
`volume_root` (the vanilla encoder of the module ablation, which reads the volume itself) loads the cached
192x192x96 volume in place of the image features, under the same key.
`swap_evidence=True` gives volume i the evidence (tensors and text prefix) of volume derangement[i], so no volume
keeps its own (evidence-swap control); the derangement is drawn over the full volume list, so subsetting must not
change it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.ecw.conditioning import STATE_PRESENT, EvidenceConditioningIndex

REPORTED_ARM = "evidence"
ARMS = (REPORTED_ARM, "image")
SHUFFLE_SEED = 1701


def arm_flags(arm: str) -> Tuple[bool, bool]:
    """(evidence on, image on) of an arm."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    return arm == REPORTED_ARM, arm == "image"


def derangement(count: int, seed: int) -> List[int]:
    """A permutation with no fixed point."""
    if count < 2:
        raise ValueError("a derangement needs at least two elements")
    generator = torch.Generator().manual_seed(seed)
    while True:
        order = torch.randperm(count, generator=generator).tolist()
        if all(order[i] != i for i in range(count)):
            return order


def verbalise(states: torch.Tensor, findings: Sequence[str], global_slots: Sequence[int],
              mined: Sequence[str] = (), exemplar: str = "") -> str:
    """Present global findings in plain words (absence is conveyed by omission), then the present report-mined
    findings (`src.edm.evidence.aux`) and the retrieved exemplar sentences (`src.ecw.retrieval`)."""
    present = [findings[offset] for offset, slot in enumerate(global_slots)
               if int(states[slot]) == STATE_PRESENT]
    text = "evidence " + (" ; ".join(name.lower() for name in present) if present else "none")
    if mined:
        text += " ; findings " + " ; ".join(mined)
    if exemplar:
        text += " ; similar " + exemplar
    return text


class WriterDataset(Dataset):
    """`reports=None` builds decode-only items (seed ids carry the prefix, no report text)."""

    def __init__(self, volumes: Sequence[str], index: EvidenceConditioningIndex, features_dir: Path,
                 tokenizer, arm: str, reports: Optional[Dict[str, str]] = None,
                 swap_evidence: bool = False, mined: Optional[Dict[str, List[str]]] = None,
                 exemplars: Optional[Dict[str, str]] = None, volume_root: Optional[Path] = None) -> None:
        self.evidence_on = arm_flags(arm)[0]
        if swap_evidence and not self.evidence_on:
            raise ValueError(f"evidence swap needs an arm that reads the evidence, not {arm!r}")
        self.volumes = list(volumes)
        self.index = index
        self.features_dir = Path(features_dir)
        self.volume_root = Path(volume_root) if volume_root is not None else None
        self.tokenizer = tokenizer
        self.reports = reports
        self.evidence_source = (derangement(len(self.volumes), SHUFFLE_SEED)
                                if swap_evidence else list(range(len(self.volumes))))
        self.global_slots = [slot.index for slot in index.global_slots]
        self.global_findings = [slot.finding for slot in index.global_slots]
        self.mined, self.exemplars = mined or {}, exemplars or {}

    def __len__(self) -> int:
        return len(self.volumes)

    def __getitem__(self, position: int) -> Dict[str, object]:
        volume = self.volumes[position]
        source = self.volumes[self.evidence_source[position]]
        image = (torch.from_numpy(np.load(self.volume_root / f"{volume}.npy")) if self.volume_root is not None else
                 torch.load(self.features_dir / f"{volume}.nii.gz.pt", map_location="cpu",
                            weights_only=True)["a_vis_seq"].float())
        evidence = self.index.get(source)
        prefix = (verbalise(evidence["evidence_state"], self.global_findings, self.global_slots,
                            self.mined.get(source, ()), self.exemplars.get(source, ""))
                  if self.evidence_on else "")
        ids = self.tokenizer.encode(self.reports[volume] if self.reports is not None else "", prefix)
        return {
            "volume_id": volume,
            "evidence_source": source,
            "a_vis_seq": image,
            "input_ids": torch.tensor(ids[:-1], dtype=torch.long),
            "labels": torch.tensor(ids[1:], dtype=torch.long),
            **evidence,
        }


def collate(items: Sequence[Dict[str, object]], pad_id: int, prefix_length: int) -> Dict[str, object]:
    longest = max(int(item["input_ids"].shape[0]) for item in items)

    def pad(key: str, fill: int) -> torch.Tensor:
        out = torch.full((len(items), longest), fill, dtype=torch.long)
        for row, item in enumerate(items):
            out[row, : item[key].shape[0]] = item[key]
        return out

    labels = pad("labels", -100)
    # The prefix is conditioning, not a target: labels are shifted by one, so it occupies 0..L-2.
    labels[:, : prefix_length - 1] = -100
    return {
        "volume_id": [item["volume_id"] for item in items],
        "evidence_source": [item["evidence_source"] for item in items],
        "a_vis_seq": torch.stack([item["a_vis_seq"] for item in items]),
        "evidence_value": torch.stack([item["evidence_value"] for item in items]),
        "evidence_state": torch.stack([item["evidence_state"] for item in items]),
        "evidence_mask": torch.stack([item["evidence_mask"] for item in items]),
        "input_ids": pad("input_ids", pad_id),
        "labels": labels,
    }
