"""Evidence records -> fixed-slot conditioning tensors.

Input: a records directory (manifest.json + <volume>.jsonl, 25 records per volume).
Output: per volume, `evidence_value` (slots x CHANNEL_NAMES), `evidence_state`, `evidence_mask`.
Slot order comes from the manifest (global findings, then published region pairs), so slot i
is the same finding in every volume. A missing record is its own state, never a silent 0.0.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

STATE_ABSENT, STATE_PRESENT, STATE_UNKNOWN, STATE_MISSING = 0, 1, 2, 3
STATE_NAMES = ("absent", "present", "unknown", "missing")

# The probability sits beside a one-hot state so no probability can be mistaken for "no evidence".
CHANNEL_NAMES = (
    "calibrated_probability",
    "uncertainty",
    "is_present",
    "is_absent",
    "is_unknown",
    "is_missing",
)
NUM_CHANNELS = len(CHANNEL_NAMES)
PROBABILITY = CHANNEL_NAMES.index("calibrated_probability")
UNCERTAINTY = CHANNEL_NAMES.index("uncertainty")

FAMILY_GLOBAL, FAMILY_REGION = 0, 1
# Family-embedding rows. Three, as in the trained checkpoints (a third family never carries slots).
NUM_FAMILIES = 3


@dataclass(frozen=True)
class Slot:
    index: int
    family: int
    finding: str
    anatomy: Optional[str]

    @property
    def record_id(self) -> str:
        return self.finding if self.anatomy is None else f"{self.finding}@{self.anatomy}"


class EvidenceConditioningIndex:
    """Reads an evidence records directory into fixed-slot conditioning tensors."""

    def __init__(self, records_root: str | Path) -> None:
        self.records_root = Path(records_root)
        manifest_path = self.records_root / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"{manifest_path} is absent; the slot order must come from the records manifest")
        self.manifest = json.loads(manifest_path.read_text())
        if self.manifest.get("state") != "complete":
            raise ValueError(f"{manifest_path} has state={self.manifest.get('state')!r}, not 'complete'")

        self.slots: List[Slot] = []
        for finding in self.manifest["global_thresholds"]:      # key order = CT-RATE label order
            self.slots.append(Slot(len(self.slots), FAMILY_GLOBAL, finding, None))
        for pair in self.manifest["region_published_pairs"]:
            self.slots.append(Slot(len(self.slots), FAMILY_REGION, pair["finding"], pair["anatomy"]))

        self.slot_by_key: Dict[Tuple[str, Optional[str]], Slot] = {}
        for slot in self.slots:
            key = (slot.finding, slot.anatomy)
            if key in self.slot_by_key:
                raise ValueError(f"duplicate slot {slot.record_id!r} in the manifest ordering")
            self.slot_by_key[key] = slot

        self.record_ids: Tuple[str, ...] = tuple(s.record_id for s in self.slots)
        self.family_ids = torch.tensor([s.family for s in self.slots], dtype=torch.long)
        self.slot_ids = torch.arange(len(self.slots), dtype=torch.long)

    @property
    def num_slots(self) -> int:
        return len(self.slots)

    @property
    def global_slots(self) -> List[Slot]:
        return [slot for slot in self.slots if slot.family == FAMILY_GLOBAL]

    def get(self, volume_id: str) -> Dict[str, torch.Tensor]:
        """Conditioning tensors of one volume; a volume without records is an error."""
        value = torch.zeros((self.num_slots, NUM_CHANNELS), dtype=torch.float32)
        state = torch.full((self.num_slots,), STATE_MISSING, dtype=torch.long)
        # Every cell starts as missing; a record that never arrives stays missing, not 0.0.
        value[:, CHANNEL_NAMES.index("is_missing")] = 1.0

        path = self.records_root / f"{volume_id}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"no evidence records for volume {volume_id!r} at {path}")

        seen: set = set()
        for line_number, line in enumerate(path.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            key = (record["finding"], record.get("anatomy"))
            slot = self.slot_by_key.get(key)
            if slot is None:
                raise ValueError(f"{path} line {line_number}: record {key} has no slot in the manifest")
            if key in seen:
                raise ValueError(f"{path} line {line_number}: duplicate record for {slot.record_id!r}")
            seen.add(key)
            self._fill(value, state, slot.index, record, f"{path} line {line_number}")

        # Only present/absent cells carry a probability the decoder may condition on.
        available = (state == STATE_PRESENT) | (state == STATE_ABSENT)
        return {"evidence_value": value, "evidence_state": state, "evidence_mask": available}

    @staticmethod
    def _fill(value: torch.Tensor, state: torch.Tensor, row: int, record: dict, where: str) -> None:
        raw_state = record.get("state")
        if raw_state not in ("present", "absent", "unknown"):
            raise ValueError(f"{where}: state={raw_state!r} is outside the record schema")
        value[row] = 0.0
        if raw_state == "unknown":          # published pair whose anatomy mask is unavailable
            state[row] = STATE_UNKNOWN
            value[row, CHANNEL_NAMES.index("is_unknown")] = 1.0
            return
        probability = record.get("calibrated_probability")
        if probability is None:
            raise ValueError(f"{where}: state={raw_state!r} with a null calibrated_probability")
        probability = float(probability)
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"{where}: calibrated_probability={probability} is outside [0, 1]")
        state[row] = STATE_PRESENT if raw_state == "present" else STATE_ABSENT
        value[row, PROBABILITY] = probability
        uncertainty = record.get("uncertainty")
        value[row, UNCERTAINTY] = 0.0 if uncertainty is None else float(uncertainty)
        value[row, CHANNEL_NAMES.index("is_present")] = 1.0 if raw_state == "present" else 0.0
        value[row, CHANNEL_NAMES.index("is_absent")] = 1.0 if raw_state == "absent" else 0.0
