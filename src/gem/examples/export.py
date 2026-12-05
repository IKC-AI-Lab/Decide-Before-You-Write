"""Copy the files of the selected example volumes from an inference run into example/<volume>/.

    python -m src.gem.examples.export [--runs <WORK_ROOT>/examples/qwen_low] [--selection <WORK_ROOT>/examples/selection.json]
                                      [--out <repo>/example]

--runs is the --out directory of `python -m src.common.infer --rag`. Per selected volume exactly five files are copied
to <out>/<volume>/: report.txt, explanation.md (the LLM-written GEM report, explanation.rag.md of the run),
explanation.json, evidence.jsonl and timing.json. Nothing else is written to <out>.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from src.common import paths

FILES = {"report.txt": "report.txt", "explanation.rag.md": "explanation.md", "explanation.json": "explanation.json",
         "evidence.jsonl": "evidence.jsonl", "timing.json": "timing.json"}   # run file -> exported name


def main() -> int:
    examples = paths.WORK_ROOT / "examples"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=examples / "qwen_low")
    parser.add_argument("--selection", type=Path, default=examples / "selection.json")
    parser.add_argument("--out", type=Path, default=paths.REPO_ROOT / "example")
    args = parser.parse_args()
    volumes = json.loads(args.selection.read_text(encoding="utf-8"))["selected"]
    missing = [str(args.runs / v / f) for v in volumes for f in FILES if not (args.runs / v / f).is_file()]
    if missing:
        raise SystemExit("missing run files:\n" + "\n".join(missing))
    for volume in volumes:
        target = args.out / volume
        target.mkdir(parents=True, exist_ok=True)
        for source, name in FILES.items():
            shutil.copyfile(args.runs / volume / source, target / name)
        print(target, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
