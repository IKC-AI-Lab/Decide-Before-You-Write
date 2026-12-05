"""Casing table for the lower-case completion tail ("ct" -> "CT", sentence capitals).

Fit (CLI): majority casing of every word at non-sentence-initial positions of the TRAINING
reports (never dev/valid), plus whether ";" / ":" are followed by a capital more often than not.
Apply: `recase(text, table)` changes letter case only.

    python -m src.ecw.recase [--reports-csv CSV] [--volumes LIST] [--output JSON]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Iterable

SCHEMA = "crgm_recase_table/1"
MAJORITY = 0.5
CLAUSE_MARKS = (";", ":")

_WORD = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)*")
_EDGE = re.compile(r"^[^\w]+|[^\w]+$")


def fit(reports: Iterable[str]) -> Dict:
    forms: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    after = {mark: collections.Counter() for mark in CLAUSE_MARKS}
    n_reports = 0
    for report in reports:
        n_reports += 1
        words = str(report).split()
        for i, word in enumerate(words):
            previous = words[i - 1] if i else ""
            mark = previous[-1:] if previous else ""
            if mark in after and word[:1].isalpha():
                after[mark][word[:1].isupper()] += 1
            if i == 0 or previous.endswith(".") or mark in after:
                continue
            core = _EDGE.sub("", word)
            if core:
                forms[core.lower()][core] += 1
    table = {}
    for lower, counter in forms.items():
        best, count = counter.most_common(1)[0]
        if best != lower and count / sum(counter.values()) > MAJORITY:
            table[lower] = best
    rates = {mark: after[mark][True] / max(1, sum(after[mark].values())) for mark in CLAUSE_MARKS}
    return {
        "schema": SCHEMA,
        "majority": MAJORITY,
        "reports": n_reports,
        "words": dict(sorted(table.items())),
        "clause_capital_rate": rates,
        "clause_counts": {mark: sum(after[mark].values()) for mark in CLAUSE_MARKS},
        "capitalise_after": [mark for mark in CLAUSE_MARKS if rates[mark] > MAJORITY],
    }


def _capitalise_sentences(text: str) -> str:
    chars = list(text)
    start = True
    for i, ch in enumerate(chars):
        if start and ch.isalpha():
            chars[i] = ch.upper()
            start = False
        elif start and ch.isdigit():
            start = False
        if ch == "." and not (0 < i < len(chars) - 1
                              and chars[i - 1].isdigit() and chars[i + 1].isdigit()):
            start = True
    return "".join(chars)


def recase(text: str, table: Dict) -> str:
    words = table["words"]
    text = _WORD.sub(lambda match: words.get(match.group(0), match.group(0)), text)
    for mark in table["capitalise_after"]:
        text = re.sub(re.escape(mark) + r"(\s+)([a-z])",
                      lambda match, m=mark: m + match.group(1) + match.group(2).upper(), text)
    return _capitalise_sentences(text)


def load_table(path: Path) -> Dict:
    """A missing or foreign file is an error, never a silent no-op."""
    table = json.loads(Path(path).read_text(encoding="utf-8"))
    if table.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {table.get('schema')!r}, expected {SCHEMA!r}")
    for key in ("words", "capitalise_after"):
        if key not in table:
            raise ValueError(f"{path}: missing {key!r}")
    return table


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> int:
    from src.common import paths
    from src.common.reports import load_reports, read_volume_list

    parser = argparse.ArgumentParser(description="Fit the casing table on the training reports.")
    parser.add_argument("--reports-csv", type=Path, default=None, help="default: train_region_report.csv")
    parser.add_argument("--volumes", type=Path, default=None, help="TRAINING volume list (default: splits/train_volumes.txt)")
    parser.add_argument("--output", type=Path, default=paths.RECASE_TABLE)
    args = parser.parse_args()
    reports_csv = args.reports_csv or paths.reports_csv("train")
    volumes_file = args.volumes or paths.SPLITS / "train_volumes.txt"

    volumes = [v.removesuffix(".nii.gz") for v in read_volume_list(volumes_file)]
    reports = load_reports(reports_csv, volumes)
    table = fit(reports[v] for v in volumes)
    table["provenance"] = {"reports_csv_sha256": _sha256(reports_csv),
                           "volumes_sha256": _sha256(volumes_file), "volume_count": len(volumes)}
    if args.output.exists():
        raise FileExistsError(f"{args.output} exists; delete it to refit")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(table, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(f"{args.output}: {len(table['words'])} words, capitalise after {table['capitalise_after']}, "
          f"{table['reports']} reports")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
