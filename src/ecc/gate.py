"""Confidence gate: gated copies of the two decision roots ECC reads.

A (volume, finding) pair is gated when its global record in the source root is `present` with calibrated_probability
< tau:
  --source decisions        the decisions root (CT_EVIDENCE, Platt-calibrated probabilities), whose `present` findings
                           are the ones the final report states;
  --source refined          the refined root (refined scores).
Gated pairs become `unknown` in the refined root (read by the override filter and completion, src.ecc.override)
and in the decisions root (read by the consensus edit, src.ecc.consensus); everything else, manifests included,
is copied unchanged. tau is chosen on dev (stage 15).

python -m src.ecc.gate --refined R --decisions D --tau 0.3 [--source decisions] [--splits dev valid] --out OUT
  -> OUT/refined/<split>/*.jsonl, OUT/decisions/<split>/*.jsonl, OUT/gate_stats.json
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def gate_split(refined: Path, decisions: Path, out: Path, split: str, tau: float, source: str = "refined") -> dict:
    for kind, src in (("refined", refined), ("decisions", decisions)):
        (out / kind / split).mkdir(parents=True)
        for f in (src / split).iterdir():
            if f.suffix != ".jsonl":
                shutil.copy(f, out / kind / split / f.name)
    present, gated, changed = 0, 0, 0
    for f in sorted((refined / split).glob("*.jsonl")):
        ref, dec = read(f), read(decisions / split / f.name)
        globals_present = [r for r in (dec if source == "decisions" else ref)
                           if r.get("anatomy") is None and r["state"] == "present"]
        gate = {r["finding"] for r in globals_present if r["calibrated_probability"] < tau}
        present += len(globals_present)
        gated += len(gate)
        for r in ref:
            if r.get("anatomy") is None and r["finding"] in gate and r["state"] == "present":
                r["state"] = "unknown"
        write(out / "refined" / split / f.name, ref)
        for r in dec:
            if r.get("anatomy") is None and r["finding"] in gate and r["state"] == "present":
                r["state"] = "unknown"
                changed += 1
        write(out / "decisions" / split / f.name, dec)
    return {f"{source}_present": present, "gated": gated, "gated_share": gated / max(present, 1),
            "decisions_present_changed": changed}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--refined", type=Path, required=True)
    ap.add_argument("--decisions", type=Path, required=True)
    ap.add_argument("--tau", type=float, required=True)
    ap.add_argument("--source", choices=("refined", "decisions"), default="refined",
                    help="root whose `present` calibrated probabilities are gated "
                         "(refined: refined-score gate; decisions: decision-probability gate)")
    ap.add_argument("--splits", nargs="+", default=["dev", "valid"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    stats = {"tau": a.tau, "source": a.source, "gate_state": "unknown"}
    for split in a.splits:
        stats[split] = gate_split(a.refined, a.decisions, a.out, split, a.tau, a.source)
    (a.out / "gate_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
