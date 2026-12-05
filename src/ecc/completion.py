"""ECC (evidence consistency check), completion: state the findings the evidence marks present and the narrative left
unsaid, in the dataset's own wording and in their region (the phrase bank), and drop sentences the narrative repeats
verbatim.

Each missing finding is written as the training reports state it (`src.ecc.phrases`: the most frequent training
region sentence the ECC extractor reads as that finding) and inserted after the narrative's last sentence of that
region, or before the first sentence of a later region. A finding without a training phrase gets a plain
"<finding> is present." sentence at the end.

`respect-narrative`: a finding the narrative explicitly denied is not added (otherwise the report contradicts
itself). The narrative keeps its own wording and casing.
"""
from __future__ import annotations

import re
from typing import Sequence

import torch

from src.common import clinical_f1 as metric
from src.ecw.conditioning import STATE_PRESENT
from src.ecw.recase import recase

COMPLETION_PHRASE = {
    "Medical material": "a stent is present",
    "Arterial wall calcification": "arterial wall calcification is present",
    "Cardiomegaly": "cardiomegaly is present",
    "Pericardial effusion": "pericardial effusion is present",
    "Coronary artery wall calcification": "coronary artery wall calcification is present",
    "Hiatal hernia": "hiatal hernia is present",
    "Lymphadenopathy": "lymphadenopathy is present",
    "Emphysema": "emphysema is present",
    "Atelectasis": "atelectasis is present",
    "Lung nodule": "a lung nodule is present",
    "Lung opacity": "lung opacity is present",
    "Pulmonary fibrotic sequela": "pulmonary fibrotic sequela is present",
    "Pleural effusion": "pleural effusion is present",
    "Mosaic attenuation pattern": "mosaic attenuation pattern is present",
    "Peribronchial thickening": "peribronchial thickening is present",
    "Consolidation": "consolidation is present",
    "Bronchiectasis": "bronchiectasis is present",
    "Interlobular septal thickening": "interlobular septal thickening is present",
}


# "no nodular or infiltrative lesion": a coordinated adjective shares the head noun, read as "nodular lesion or
# infiltrative lesion" so the extractor's "nodular (lesion|...)" pattern sees the denial.
_COORD = re.compile(r"\b(\w+) (or|and) (\w+) (lesions?|densit\w*|opacit\w*|formations?)\b")


def negated_by_narrative(text: str) -> set:
    """Labels whose pattern matches inside a clause the extractor judges negated or normal.

    `label_text` returns one binary per label, so "no pleural effusion" and "never mentioned"
    look alike; this re-scans with the extractor's own patterns to tell them apart.
    """
    denied = set()
    text = _COORD.sub(lambda m: f"{m[1]} {m[4]} {m[2]} {m[3]} {m[4]}", (text or "").lower())
    for sentence in metric._SENT_SPLIT.split(text):
        for clause in metric._CLAUSE_SPLIT.split(sentence):
            clause = clause.strip()
            if not clause:
                continue
            negated = bool(metric._NEG_POST.search(clause) or metric._NEG_PRE.search(clause))
            if not (negated or (bool(metric._NORMAL.search(clause)) and not negated)):
                continue
            for label, patterns in metric._COMPILED.items():
                if any(p.search(clause) for p in patterns):
                    denied.add(label)
    return denied


def evidence_row(states: torch.Tensor, findings: Sequence[str], global_slots: Sequence[int]) -> list:
    """1 per extractor label whose global-finding slot is present, in `metric.LABELS` order."""
    row = [0] * len(metric.LABELS)
    for offset, slot in enumerate(global_slots):
        if int(states[slot]) == STATE_PRESENT:
            row[metric.LABELS.index(findings[offset])] = 1
    return row


def decision_row(records_root, volume: str) -> list:
    """1 per extractor label whose global record in `records_root` is present, in `metric.LABELS` order."""
    import json
    from pathlib import Path
    row = [0] * len(metric.LABELS)
    for line in (Path(records_root) / f"{volume}.jsonl").read_text().splitlines():
        record = json.loads(line) if line.strip() else None
        if record and record.get("anatomy") is None and record["state"] == "present":
            row[metric.LABELS.index(record["finding"])] = 1
    return row


def complete_report(text: str, row: Sequence[int], table: dict, bank: dict) -> str:
    """Narrative without repeated sentences, with each missing evidence-present finding inserted in its region."""
    from src.common.reports import REGION_ORDER
    from src.ecc.phrases import key, sentences
    sents, seen = [], set()
    for sentence in sentences(text):
        if key(sentence) not in seen:
            seen.add(key(sentence))
            sents.append(sentence)
    stated = metric.label_text(text)
    denied = negated_by_narrative(text)
    missing = [metric.LABELS[i] for i, present in enumerate(row)
               if present == 1 and stated[metric.LABELS[i]] != 1 and metric.LABELS[i] not in denied]
    regions = [bank["sentence_region"].get(key(s)) for s in sents]
    rank = {region: i for i, region in enumerate(REGION_ORDER)}
    for finding in missing:
        entry = bank["findings"].get(finding)
        if entry is None:
            phrase, region = recase(COMPLETION_PHRASE[finding] + ".", table), None
            phrase = phrase[:1].upper() + phrase[1:]
        else:
            phrase, region = entry["sentence"], entry["region"]
        if region in regions:
            at = max(i for i, r in enumerate(regions) if r == region) + 1
        elif region is not None:
            later = [i for i, r in enumerate(regions) if r is not None and rank.get(r, -1) > rank.get(region, -1)]
            at = min(later) if later else len(sents)
        else:
            at = len(sents)
        sents.insert(at, phrase)
        regions.insert(at, region)
    return " ".join(sents)
