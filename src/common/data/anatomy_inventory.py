"""Route each of the 210 RadGenome anatomy masks to a reliability tier.

Inputs: anatomy candidates and train mask-quality summary (scope.py), thresholds YAML.
Output (ANATOMY_INVENTORY): CSV with one row per anatomy, in candidate order. Downstream
stages read `anatomy` and `d2_routing_tier` only: core/expanded rows are the 195 primary
region channels (row order defines the channel order), oracle_control_only/
research_masked_unknown rows stay in the file but never become channels.
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

import yaml

from src.common import paths
from src.common.data import scope

DEFAULT_CONFIG = paths.REPO_ROOT / "configs" / "anatomy_inventory.yaml"
FIELDS = ["anatomy", "category", "readable_rate_train", "nonempty_rate_train", "binary_rate_train",
          "finite_affine_rate_train", "d2_routing_tier"]


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def build(candidates: Path, quality: Path, config: Path, output: Path) -> list[dict]:
    thresholds = yaml.safe_load(config.read_text())["thresholds"]
    quality_rows = {normalize(row["anatomy"]): row for row in read_rows(quality)}
    rows = []
    for candidate in read_rows(candidates):
        anatomy = normalize(candidate["anatomy"])
        if anatomy not in quality_rows:
            raise RuntimeError(f"Missing quality row for {anatomy}")
        q = quality_rows[anatomy]
        readable_rate = int(q["readable"]) / int(q["expected_volumes"])
        nonempty_rate = float(q["nonempty_rate"])
        binary_rate = float(q["binary_rate"])
        affine_rate = float(q["finite_affine_rate"])
        base_pass = (readable_rate >= thresholds["readable_rate_min"]
                     and binary_rate >= thresholds["binary_rate_min"]
                     and affine_rate >= thresholds["finite_affine_rate_min"])
        if candidate["category"] == "pathology":
            tier = "oracle_control_only"
        elif base_pass and nonempty_rate >= thresholds["core_nonempty_rate_min"]:
            tier = "core"
        elif base_pass and nonempty_rate >= thresholds["expanded_nonempty_rate_min"]:
            tier = "expanded"
        else:
            tier = "research_masked_unknown"
        rows.append({"anatomy": candidate["anatomy"], "category": candidate["category"],
                     "readable_rate_train": readable_rate, "nonempty_rate_train": nonempty_rate,
                     "binary_rate_train": binary_rate, "finite_affine_rate_train": affine_rate,
                     "d2_routing_tier": tier})
    if len(rows) != 210 or len({r["anatomy"] for r in rows}) != 210:
        raise RuntimeError("inventory must contain exactly 210 unique anatomies")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(dict(Counter(r["d2_routing_tier"] for r in rows)), "->", output)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=scope.CANDIDATES)
    parser.add_argument("--quality", type=Path, default=scope.QUALITY_CSV)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=paths.ANATOMY_INVENTORY)
    args = parser.parse_args()
    build(args.candidates, args.quality, args.config, args.output)


if __name__ == "__main__":
    main()
