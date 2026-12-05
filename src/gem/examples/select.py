"""Pick the example volumes by GEM support labels, in two steps.

    python -m src.gem.examples.select [--explanations DIR] [--candidates 10]   # step 1 -> <WORK_ROOT>/examples/selection.json
    python -m src.gem.examples.select --confirm <runs>/candidates [--n 7]      # step 2, after src.common.infer --explain

Rule: among the reports whose every claim is `supported` (no weakly supported, contradicted or unsupported claim),
the most supported claims first, then the most supported present-findings, then the fewest evidence-present findings
the report does not mention, then the volume id; one volume per patient.
Step 1 ranks the GEM run of the final system (EXPLANATIONS/final_seed42_valid, batch evidence) and keeps the top
candidates. Step 2 applies the same rule to the GEM output of the one-CT pipeline (`src.common.infer --explain`) on
those candidates: its evidence probabilities differ from the batch run by up to ~1e-3 (GPU batch numerics), which can
change a greedy token, so the shown reports are selected on the pipeline that produces them. Only GEM bundles are read
(report vs the model's own evidence), no ground truth. The examples are the best-supported reports, not typical ones.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.common import paths
from src.common.reports import patient_of


def row(bundle: dict) -> dict:
    counts = bundle["label_counts"]
    claims = [c for s in bundle["sentences"] for c in s["claims"]]
    return {"volume": bundle["volume"], "supported": counts["supported"],
            "weakly_supported": counts["weakly_supported"], "contradicted": counts["contradicted"],
            "unsupported": counts["unsupported"], "contextual": counts["contextual"],
            "supported_present": sum(c["label"] == "supported" and c["polarity"] == "present" for c in claims),
            "present_not_mentioned": len(bundle["evidence_present_not_mentioned"])}


def all_supported(r: dict) -> bool:
    return r["weakly_supported"] == r["contradicted"] == r["unsupported"] == 0


def ranked(rows: list[dict], n: int) -> list[dict]:
    """Rows that pass the rule, best first, one per patient, at most n."""
    clean = sorted(filter(all_supported, rows),
                   key=lambda r: (-r["supported"], -r["supported_present"], r["present_not_mentioned"], r["volume"]))
    out, patients = [], set()
    for r in clean:
        if patient_of(r["volume"]) not in patients and len(out) < n:
            out.append(r)
            patients.add(patient_of(r["volume"]))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--explanations", type=Path, default=paths.EXPLANATIONS / "final_seed42_valid")
    parser.add_argument("--candidates", type=int, default=10, help="step 1: candidates kept for step 2")
    parser.add_argument("--confirm", type=Path, help="step 2: <dir>/<volume>/explanation.json of the one-CT pipeline")
    parser.add_argument("--n", type=int, default=7)
    parser.add_argument("--out", type=Path, default=paths.WORK_ROOT / "examples" / "selection.json")
    args = parser.parse_args()
    rule = " ".join(__doc__.split("Rule: ")[1].split("\nStep 1")[0].split())

    if args.confirm is None:
        rows = [row(json.loads(p.read_text(encoding="utf-8"))) for p in sorted(args.explanations.glob("*.json"))
                if p.name != "summary.json"]
        top = ranked(rows, args.candidates)
        result = {"rule": rule, "step1_source": f"explanations/{args.explanations.name} (batch evidence)",
                  "volumes_ranked": len(rows), "volumes_all_claims_supported": sum(map(all_supported, rows)),
                  "candidates": [{"rank": i + 1, **r} for i, r in enumerate(top)]}
        print(json.dumps({"candidates": [r["volume"] for r in top]}))
    else:
        result = json.loads(args.out.read_text(encoding="utf-8"))
        rows = [row(json.loads((args.confirm / c["volume"] / "explanation.json").read_text(encoding="utf-8")))
                for c in result["candidates"]]
        chosen = ranked(rows, args.n)
        result.update({"step2_source": "src.common.infer --explain on each candidate (one-CT pipeline)",
                       "step2": {r["volume"]: r for r in rows}, "selected": [r["volume"] for r in chosen]})
        print(json.dumps({"selected": result["selected"]}))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
