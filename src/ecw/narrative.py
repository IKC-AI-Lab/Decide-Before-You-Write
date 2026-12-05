"""The no-completion view of a completed decode: `generated` <- `narrative`, `completion` <- false.

    python -m src.ecw.narrative <completed>/generations.json <out>/generations.json [--run-id NAME]

Equal to decoding again with `--no-completion` (greedy decoding is deterministic and completion only appends),
so the evidence-consistency ablation costs no second decode.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def narrative_view(payload: dict, run_id: str | None = None) -> dict:
    if not payload.get("completion", False):
        raise SystemExit("input is already a no-completion decode")
    rows = []
    for item in payload["generations"]:
        if "narrative" not in item:
            raise SystemExit(f"{item['volume']}: no narrative field (decoded before it was recorded)")
        rows.append({"volume": item["volume"], "evidence_source": item["evidence_source"],
                     "generated": item["narrative"]})
    view = {key: value for key, value in payload.items() if key != "generations"}
    view.update(completion=False, generations=rows, derived_from=payload["run_id"])
    if run_id:
        view["run_id"] = run_id
    return view


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    view = narrative_view(json.loads(args.source.read_text(encoding="utf-8")), args.run_id)
    args.target.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(view, indent=1) + "\n")
    os.replace(temporary, args.target)
    print(f"wrote {len(view['generations'])} narratives to {args.target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
