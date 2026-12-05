"""Per-volume anatomy-by-finding targets for region-level supervision (v1, fine nodes only).

Input: RadGenome presence-VQA tables, anatomy inventory, split lists, CT-RATE volume labels.
A VQA row is attached to every fine anatomy node named in its hierarchy path (rows naming
only coarse nodes are dropped) and its finding phrase is mapped onto the 18 CT-RATE labels.
Findings whose volume-level aggregate recovers < 30% of the CT-RATE positives or has < 30%
precision are dropped (left unknown).
Output (REGION_TARGETS): `<volume>.npz` {channel int16, finding int8, status int8 (1 present,
0 absent)} indexed over the core/expanded inventory rows, plus manifest.json (validation).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import paths
from src.common.reports import read_volume_list

# Term lists per CT-RATE label; an empty list means the label cannot be mapped from VQA text.
FINDING_TERMS: dict[str, list[str]] = {
    "Medical material": [],
    "Arterial wall calcification": ["atheroma", "atherosclerotic", "atherosclerosis"],
    "Cardiomegaly": ["cardiomegaly", "wider than normal", "larger than normal"],
    "Pericardial effusion": ["pericardial effusion"],
    "Coronary artery wall calcification": ["coronary"],
    "Hiatal hernia": ["hiatal hernia"],
    "Lymphadenopathy": ["lymph node", "lymphadenopathy"],
    "Emphysema": ["emphysema", "emphysematous"],
    "Atelectasis": ["atelectasis", "atelectatic"],
    "Lung nodule": ["nodule", "nodular"],
    "Lung opacity": ["opacity", "opacities"],
    "Pulmonary fibrotic sequela": ["fibrosis", "fibrotic", "sequela"],
    "Pleural effusion": ["pleural effusion"],
    "Mosaic attenuation pattern": ["mosaic attenuation"],
    "Peribronchial thickening": ["peribronchial thickening", "peribronchial thickness"],
    "Consolidation": ["consolidation"],
    "Bronchiectasis": ["bronchiectasis", "bronchiectatic"],
    "Interlobular septal thickening": [],
}

PRESENT, ABSENT = 1, 0


def normalise(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def phrase_parts(finding: str) -> list[str]:
    return [part.strip() for part in re.split(r"[;,]", normalise(finding)) if part.strip()]


def collect_targets(radgenome_files: Path, channel_of: dict[str, int], known: set[str]):
    findings = list(FINDING_TERMS)
    targets: dict[str, dict[tuple[int, int], int]] = defaultdict(dict)
    rows_read = matched_rows = dropped = 0
    for prefix in ("train", "validation"):
        frame = pd.read_csv(radgenome_files / f"{prefix}_vqa_presence.csv",
                            usecols=["Volumename", "Anatomy", "Finding", "Presence"])
        print(f"{prefix}_vqa_presence.csv: {len(frame):,} rows", flush=True)
        for volume, anatomy, finding, presence in frame.itertuples(index=False):
            rows_read += 1
            name = str(volume).removesuffix(".nii.gz")
            if name not in known:
                continue
            status = normalise(presence)
            if status.startswith("yes"):
                value = PRESENT
            elif status.startswith("no"):
                value = ABSENT
            else:
                continue
            channels = [channel_of[node.strip()] for node in normalise(anatomy).split("/")
                        if node.strip() in channel_of]
            if not channels:
                dropped += 1
                continue
            hit = False
            for part in phrase_parts(finding):
                for index, label in enumerate(findings):
                    if any(term in part for term in FINDING_TERMS[label]):
                        hit = True
                        for channel in channels:
                            key = (channel, index)
                            # a positive anywhere wins over an absent
                            if targets[name].get(key) != PRESENT:
                                targets[name][key] = value
            matched_rows += hit
    print(f"rows read {rows_read:,}; mapped {matched_rows:,}; dropped (no fine node) {dropped:,}", flush=True)
    return targets


def validate_findings(targets, labels_csvs: list[Path], min_recall: float, min_precision: float) -> dict:
    findings = list(FINDING_TERMS)
    labels = pd.concat([pd.read_csv(p) for p in labels_csvs], ignore_index=True)
    labels["stem"] = labels.VolumeName.map(lambda v: str(v).removesuffix(".nii.gz"))
    labels = labels.drop_duplicates("stem").set_index("stem")
    shared = [name for name in targets if name in labels.index]
    validation = {}
    for index, label in enumerate(findings):
        if label not in labels.columns:
            validation[label] = {"state": "label_absent_from_reference"}
            continue
        truth, predicted = [], []
        for name in shared:
            cells = [status for (_, finding_index), status in targets[name].items() if finding_index == index]
            if not cells:
                continue
            truth.append(int(labels.at[name, label]))
            predicted.append(int(any(status == PRESENT for status in cells)))
        if len(truth) < 100 or sum(truth) < 10:
            validation[label] = {"state": "insufficient_support", "volumes": len(truth), "positives": int(sum(truth))}
            continue
        t, p = np.asarray(truth), np.asarray(predicted)
        true_positive = int(((t == 1) & (p == 1)).sum())
        recall = true_positive / max(int((t == 1).sum()), 1)
        precision = true_positive / max(int((p == 1).sum()), 1)
        validation[label] = {
            "state": "usable" if recall >= min_recall and precision >= min_precision else "unreliable_masked_unknown",
            "volumes_with_region_targets": len(truth), "reference_positives": int((t == 1).sum()),
            "region_derived_positives": int((p == 1).sum()), "recall": recall, "precision": precision,
            "agreement": float((t == p).mean()),
        }
    return validation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radgenome-files", type=Path, default=None, help="default: CTERG_DATA_ROOT/radgenome_files")
    parser.add_argument("--region-inventory", type=Path, default=paths.ANATOMY_INVENTORY)
    parser.add_argument("--split-root", type=Path, default=paths.SPLITS)
    parser.add_argument("--volume-labels", type=Path, nargs="+", default=None,
                        help="default: CT-RATE train and valid predicted-label tables")
    parser.add_argument("--output-root", type=Path, default=paths.REGION_TARGETS)
    parser.add_argument("--min-volume-level-recall", type=float, default=0.30)
    parser.add_argument("--min-volume-level-precision", type=float, default=0.30)
    args = parser.parse_args()
    radgenome_files = args.radgenome_files or paths.reports_dir()
    label_csvs = args.volume_labels or [paths.label_csv("train"), paths.label_csv("valid")]

    with args.region_inventory.open() as handle:
        inventory = list(csv.DictReader(handle))
    primary = [r["anatomy"] for r in inventory if r["d2_routing_tier"] in {"core", "expanded"}]
    if len(inventory) != 210 or len(primary) != 195:
        raise RuntimeError("expected 210 inventory rows and 195 primary anatomies")
    channel_of = {normalise(name): index for index, name in enumerate(primary)}
    splits = {s: {v.removesuffix(".nii.gz") for v in read_volume_list(args.split_root / f"{s}_volumes.txt")}
              for s in ("train", "dev", "valid")}
    known = set().union(*splits.values())

    targets = collect_targets(radgenome_files, channel_of, known)
    validation = validate_findings(targets, label_csvs, args.min_volume_level_recall, args.min_volume_level_precision)
    usable = [label for label, v in validation.items() if v.get("state") == "usable"]
    usable_indices = {list(FINDING_TERMS).index(label) for label in usable}

    args.output_root.mkdir(parents=True, exist_ok=True)
    written = 0
    for name, cells in targets.items():
        kept = {key: status for key, status in cells.items() if key[1] in usable_indices}
        if not kept:
            continue
        channel = np.fromiter((k[0] for k in kept), dtype=np.int16, count=len(kept))
        finding = np.fromiter((k[1] for k in kept), dtype=np.int8, count=len(kept))
        status = np.fromiter(kept.values(), dtype=np.int8, count=len(kept))
        temporary = args.output_root / f"{name}.npz.tmp"
        with temporary.open("wb") as stream:  # a file object keeps numpy from appending its own suffix
            np.savez_compressed(stream, channel=channel, finding=finding, status=status)
        os.replace(temporary, args.output_root / f"{name}.npz")
        written += 1
    manifest = {"volumes_written": written, "findings_usable": usable,
                "findings_masked_unknown": [l for l in validation if l not in usable], "validation": validation}
    (args.output_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{written} volumes written; usable findings: {len(usable)}/{len(validation)}")


if __name__ == "__main__":
    main()
