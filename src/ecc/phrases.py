"""Phrase bank for ECC: how the dataset's own training reports state each finding, and in which region.

Fit (CLI, TRAINING region rows only, never dev/valid): for every finding of the ECC extractor
(`src.common.clinical_f1`), the most frequent training region sentence that the extractor reads as stating that
finding (positive, not negated), and that sentence's region. Also a sentence -> region table of all training region
sentences, which ECC uses to find where a region sits in a generated narrative.

    python -m src.ecc.phrases [--reports-csv CSV] [--volumes LIST] [--output JSON]

A finding without such a sentence in the training reports keeps a plain "<finding> is present." sentence placed at
the end of the report.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from src.common import paths
from src.common import clinical_f1 as metric
from src.common.reports import REGION_ORDER, read_volume_list

SCHEMA = "cterg_phrase_bank/1"
MIN_COUNT = 10         # a phrase must occur in at least this many training region rows (rarer ones are
                       # often extractor false positives, e.g. 'interlobular pleura' read as septal thickening)


def sentences(text: str) -> list[str]:
    return [s.strip() for s in metric._SENT_SPLIT.split(" ".join(str(text).split())) if s.strip()]


def key(sentence: str) -> str:
    return " ".join(sentence.lower().split()).rstrip(".")


def denied(text: str) -> set:
    from src.ecc.completion import negated_by_narrative
    return negated_by_narrative(text)


def fit(rows) -> dict:
    """rows: (region, region text) pairs of the training reports."""
    counts = {label: collections.Counter() for label in metric.LABELS}
    region_of: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for region, text in rows:
        for sentence in sentences(text):
            region_of[key(sentence)][region] += 1
            stated = metric.label_text(sentence)
            positive = [label for label in metric.LABELS if stated[label] == 1]
            if len(positive) != 1 or positive[0] in denied(sentence):
                continue           # a phrase states exactly one finding, affirmatively
            counts[positive[0]][(region, sentence)] += 1
    bank = {}
    for label, counter in counts.items():
        best = [(n, rs) for rs, n in counter.items() if n >= MIN_COUNT]
        if best:
            n, (region, sentence) = max(best)
            bank[label] = {"region": region, "sentence": sentence, "count": n}
    regions = {k: c.most_common(1)[0][0] for k, c in region_of.items()}
    return {"schema": SCHEMA, "findings": bank, "sentence_region": regions, "region_order": list(REGION_ORDER)}


def load_bank(path: Path) -> dict:
    data = json.loads(Path(path).read_text())
    if data.get("schema") != SCHEMA:
        raise SystemExit(f"{path}: not a {SCHEMA} file")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reports-csv", type=Path, default=None, help="default: train_region_report.csv")
    parser.add_argument("--volumes", type=Path, default=paths.SPLITS / "train_volumes.txt")
    parser.add_argument("--output", type=Path, default=paths.PHRASE_BANK)
    args = parser.parse_args()
    import pandas as pd
    frame = pd.read_csv(args.reports_csv or paths.reports_csv("train"), keep_default_na=False)
    volumes = set(read_volume_list(args.volumes))
    volumes |= {v + ".nii.gz" for v in volumes}
    frame = frame[frame["Volumename"].astype(str).str.strip().isin(volumes) & frame["Anatomy"].isin(REGION_ORDER)]
    bank = fit(zip(frame["Anatomy"], frame["Sentence"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(bank, indent=1) + "\n")
    print(json.dumps({f: (v["region"], v["sentence"], v["count"]) for f, v in bank["findings"].items()}, indent=1))
    print(f"{len(bank['findings'])} findings with a phrase; {len(bank['sentence_region'])} region sentences -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
