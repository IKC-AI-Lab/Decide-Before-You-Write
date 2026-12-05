"""texts.json for the LLM-based metrics (GREEN, RaTEScore): the references of a split, the patient groups and the
NAME=DECODE_DIR systems (generations.json inside), read in the project environment.

    python -m src.common.metrics.texts <out texts.json> [--split valid] NAME=DIR ...
"""
import argparse
import json
from pathlib import Path

from src.common import paths
from src.common.evaluation.compare_decodes import references
from src.common.evaluation.generations import load_generations
from src.common.metrics.stats import patient_groups


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("systems", nargs="+", help="NAME=DECODE_DIR")
    ap.add_argument("--split", default="valid")
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"exists, not overwritten: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    vols, refs = references(args.split)
    sources = dict(a.split("=", 1) for a in args.systems)
    systems = {k: load_generations(Path(v) / "generations.json", vols) for k, v in sources.items()}
    args.out.write_text(json.dumps({"dataset": paths.DATASET, "split": args.split, "volumes": vols,
                                    "groups": patient_groups(vols).tolist(), "references": refs, "sources": sources,
                                    "systems": systems}) + "\n")
    print(paths.DATASET, args.split, len(vols), list(systems), "->", args.out)


if __name__ == "__main__":
    main()
