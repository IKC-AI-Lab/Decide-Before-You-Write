"""Dev selection of the optional confidence gate (src.ecc.gate) over both gate sources, writer seed 42.

Candidates (dev only):
  decision gate  --source decisions: tau = quantile q of the calibrated probabilities of the `present` CT_EVIDENCE decisions,
      q in 0.10, 0.15, ..., 0.40;
  refined gate   --source refined:   tau = the quintile edges of the `present` CT_REFINED scores.
Each candidate runs the final system's ECC chain on the gated roots (stage 15) and is scored against the final system on dev: false stated
findings per report and CE micro precision / recall (src.common.evaluation.safety), CE_lab and BL-4
(src.common.evaluation.compare_decodes), and the GEM risk curve (src.gem.flags score).

Rule (the reviewer targets, fixed before the run):
  fewer false findings   false stated findings fall by >= 30% and CE_lab drops by <= 0.01;
  useful flags           some GEM risk threshold reaches specificity >= 0.90 with PPV >= 2 x the base rate.
  Candidates meeting both targets, else those meeting the first: the highest CE_lab within 0.002 of the best, then the
  largest drop. None meets the first: the largest drop among CE_lab losses <= 0.01. None of those: no gate.

    python -m src.ecc.gate_select grid --split dev            -> prints "<name> <source> <tau>" per candidate
    python -m src.ecc.gate_select choose --root <dir>         -> <dir>/selection.json
<dir>/<name>/ holds gate_stats.json (src.ecc.gate), safety.json, cmp/compare_dev*.json and gem_dev.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.common import paths

C3_QUANTILES = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
C2_QUANTILES = (0.2, 0.4, 0.6, 0.8)


def present_probabilities(root: Path) -> np.ndarray:
    values = []
    for f in sorted(root.glob("*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line) if line.strip() else None
            if r and r.get("anatomy") is None and r["state"] == "present":
                values.append(float(r["calibrated_probability"]))
    return np.asarray(values)


def grid(split: str) -> list[tuple[str, str, float]]:
    c3 = present_probabilities(paths.CT_EVIDENCE / split)
    c2 = present_probabilities(paths.CT_REFINED / split)
    rows = [(f"decisions_q{int(q * 100):02d}", "decisions", float(np.quantile(c3, q))) for q in C3_QUANTILES]
    rows += [(f"refined_q{int(q * 100):02d}", "refined", float(np.quantile(c2, q))) for q in C2_QUANTILES]
    return rows


def candidate(path: Path) -> dict | None:
    try:
        safety = json.loads((path / "safety.json").read_text())["systems"]
        cmp = json.loads(next((path / "cmp").glob("compare_dev*.json")).read_text())
        gem = json.loads((path / "gem_dev.json").read_text())
        stats = json.loads((path / "gate_stats.json").read_text())
    except (FileNotFoundError, StopIteration):
        return None
    a, b = safety["final"], safety["gated"]
    ce = cmp["summary"]["candidate"]["CE_off_macro"][0]
    dce = ce - cmp["summary"]["reference"]["CE_off_macro"][0]
    drop = 1 - b["false_stated"] / a["false_stated"]
    flags = [(m["sensitivity"], t) for t, m in gem["risk_curve"].items()
          if m["specificity"] >= 0.90 and m["ppv_over_base"] >= 2.0]
    return {"name": path.name, "source": stats.get("source"), "tau": stats["tau"], "false_stated_drop": drop,
            "ce_lab": ce, "delta_ce_lab": dce, "delta_bl4_seed42": cmp["paired"]["seed42"]["bl4_delta"],
            "precision": b["precision"], "recall": b["recall"], "fewer_false_findings": drop >= 0.30 and dce >= -0.01,
            "useful_flags": bool(flags)}


def choose(root: Path) -> dict:
    rows = [r for p in sorted(root.iterdir()) if p.is_dir() and (r := candidate(p))]

    def pick(c):
        best = max(r["ce_lab"] for r in c)
        return max((r for r in c if r["ce_lab"] >= best - 0.002), key=lambda r: r["false_stated_drop"])

    both = [r for r in rows if r["fewer_false_findings"] and r["useful_flags"]]
    first = [r for r in rows if r["fewer_false_findings"]]
    cheap = [r for r in rows if r["delta_ce_lab"] >= -0.01]
    if both:
        choice, why = pick(both), "both targets met"
    elif first:
        choice, why = pick(first), "fewer-false-findings target met"
    elif cheap:
        choice, why = max(cheap, key=lambda r: r["false_stated_drop"]), "targets not met: largest drop with CE loss <= 0.01"
    else:
        choice, why = None, "no candidate with CE loss <= 0.01: no gate"
    result = {"dataset": paths.DATASET, "split": "dev", "rows": rows, "choice": choice, "reason": why}
    (root / "selection.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    g = sub.add_parser("grid"); g.add_argument("--split", default="dev")
    c = sub.add_parser("choose"); c.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()
    if args.command == "grid":
        for name, source, tau in grid(args.split):
            print(name, source, f"{tau:.6f}")
    else:
        r = choose(args.root)
        print(json.dumps({"choice": r["choice"], "reason": r["reason"]}))


if __name__ == "__main__":
    main()
