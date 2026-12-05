"""Evidence-conditioned exemplar retrieval for the writer prefix (the exemplar).

For every volume, the training volume whose evidence vector is nearest (Euclidean; the 18 calibrated global
probabilities of the refined evidence followed by the report-mined probabilities of `src.edm.evidence.aux`) gives its
non-template sentences as an exemplar: the sentences of its region-combined training target that are not among the
TEMPLATE_SHARE most common training sentences. A training volume never retrieves itself, and the bank holds training
reports only. Evidence-off writer arms do not see the exemplar (it is derived from the evidence).

    python -m src.ecw.retrieval --split train      # bank = train, leave-one-out (stage 13)
    python -m src.ecw.retrieval --split dev        # dev/valid read the CT-only evidence (stage 14)
    ... --records-train <root>/train --records <root>/<split> --out-dir <dir>   # another evidence (module ablation)

Output: EXEMPLARS/<split>.json {volume: {"neighbour": id, "text": exemplar}} (or <out-dir>/<split>.json).
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from src.common import paths
from src.common.reports import read_volume_list
from src.ecc.phrases import key, sentences

TEMPLATE_SHARE = 0.01      # a sentence in at least 1% of the training targets is template, not exemplar content
MAX_SENTENCES = 4


def evidence_vectors(records_root: Path, volumes: list[str], split: str, with_mined: bool = True) -> np.ndarray:
    """The 18 calibrated global probabilities of each volume, then (with_mined) the report-mined probabilities."""
    from src.edm.evidence import aux
    from src.ecw.conditioning import EvidenceConditioningIndex
    index = EvidenceConditioningIndex(records_root)
    findings = [slot.finding for slot in index.global_slots]
    rows = []
    for v in volumes:
        g = {r["finding"]: r for r in map(json.loads, (records_root / f"{v}.jsonl").open()) if r["anatomy"] is None}
        rows.append([float(g[f]["calibrated_probability"] or 0.0) for f in findings])
    vectors = np.array(rows, dtype=np.float32)
    if with_mined and (paths.AUX_EVIDENCE / "manifest.json").is_file():
        labels, probs = aux.load_probabilities(split)
        vectors = np.concatenate([vectors, np.array([[probs.get(v, {}).get(l, 0.0) for l in labels] for v in volumes],
                                                    dtype=np.float32)], axis=1)
    return vectors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("train", "dev", "valid"), required=True)
    parser.add_argument("--records-train", type=Path, default=paths.REFINED / "train", help="evidence of the bank")
    parser.add_argument("--records", type=Path, default=None, help="evidence of the queries (default: CT_REFINED/<split>)")
    parser.add_argument("--out-dir", type=Path, default=paths.EXEMPLARS)
    args = parser.parse_args()
    records = args.records or (args.records_train if args.split == "train" else paths.CT_REFINED / args.split)
    from src.ecw.train import region_combined_targets
    train = [v.removesuffix(".nii.gz") for v in read_volume_list(paths.SPLITS / "train_volumes.txt")]
    train = [v for v in train if (args.records_train / f"{v}.jsonl").is_file()]
    targets = region_combined_targets(paths.reports_csv("train"), train)
    frequency = collections.Counter(k for v in train for k in {key(s) for s in sentences(targets[v])})
    template = {k for k, n in frequency.items() if n >= TEMPLATE_SHARE * len(train)}
    exemplar = {v: " ".join([s for s in sentences(targets[v]) if key(s) not in template][:MAX_SENTENCES]) or "none"
                for v in train}
    bank = evidence_vectors(args.records_train, train, "train")
    if args.split == "train":
        volumes, query = train, bank
    else:
        volumes = [v.removesuffix(".nii.gz") for v in read_volume_list(paths.SPLITS / f"{args.split}_volumes.txt")]
        volumes = [v for v in volumes if (records / f"{v}.jsonl").is_file()]
        query = evidence_vectors(records, volumes, args.split)
    out = {}
    for i, v in enumerate(volumes):
        distance = ((bank - query[i]) ** 2).sum(1)
        if args.split == "train":
            distance[i] = np.inf
        j = int(distance.argmin())
        out[v] = {"neighbour": train[j], "text": exemplar[train[j]]}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.split}.json").write_text(json.dumps(out) + "\n")
    if args.split == "train":         # the bank, for single-volume inference
        np.savez(args.out_dir / "bank.npz", vectors=bank, ids=np.array(train), texts=np.array([exemplar[v] for v in train]))
    print(f"{args.split}: {len(out)} exemplars; template sentences {len(template)}; "
          f"non-empty {sum(e['text'] != 'none' for e in out.values())}", flush=True)
    return 0


def nearest(vector: np.ndarray) -> str:
    """Exemplar of the training volume nearest to one evidence vector (18 global + mined probabilities)."""
    bank = np.load(paths.EXEMPLARS / "bank.npz")
    return str(bank["texts"][int(((bank["vectors"] - vector) ** 2).sum(1).argmin())])


def load(split: str) -> dict:
    """volume -> exemplar text, or {} when the stage has not run."""
    return load_file(paths.EXEMPLARS / f"{split}.json")


def load_file(path: Path) -> dict:
    """volume -> exemplar text of one exemplar file, or {} when it does not exist."""
    return {v: e["text"] for v, e in json.loads(path.read_text()).items()} if path.is_file() else {}


if __name__ == "__main__":
    raise SystemExit(main())
