"""GREEN clinically significant errors per report by type (GREEN's six categories), per system.

python -m src.common.evaluation.green_types --out X.json NAME=G1[,G2,G3] ...   (green_<name>.json files; seeds are averaged)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TYPES = ["false_finding", "missing_finding", "wrong_location", "wrong_severity", "false_comparison", "missing_comparison"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("systems", nargs="+")
    a = ap.parse_args()
    res = {}
    for spec in a.systems:
        name, files = spec.split("=", 1)
        per = [np.array([r["significant"] for r in json.loads(Path(f).read_text())["rows"]], float).mean(0) for f in files.split(",")]
        m = np.mean(per, 0)
        res[name] = {t: round(float(v), 3) for t, v in zip(TYPES, m)} | {"total": round(float(m.sum()), 3)}
        print(name, res[name])
    a.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
