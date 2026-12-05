"""Writer recipe on dev: the same epoch budget and learning-rate grid for every (decoder, arm) cell.

Per cell, seed 42 trains once per value of NEW_LR_GRID (the learning rate of the newly initialised weights; the
pretrained BioGPT weights stay at PRETRAINED_LR). Each run keeps its epoch with the lowest dev token loss
(`src.ecw.train`); the value whose run reached the lowest dev loss is the cell's recipe. Seeds 7 and 123 then train
with it. Epoch budget per dataset: ALIGN_EPOCHS epochs that train only the newly initialised weights (the pretrained
BioGPT weights frozen; every weight of the vanilla encoder-decoder is new), then EPOCHS joint epochs (both decoders).

    python -m src.ecw.recipe train --cell <dir> --output <template with {seed}> [-- extra src.ecw.train args]
        -> <dir>/grid/lr<value>/seed42/, <dir>/recipe.json, and the three seeds at --output
    python -m src.ecw.recipe choose --runs <dir> ... --out <recipe.json>
Runs src.ecw.train with $TORCHRUN (default torchrun) on $NPROC ranks (default 2); effective batch 32.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path

from src.common import paths

PRETRAINED_LR = 5e-5
NEW_LR_GRID = (2e-4, 1e-3)
EPOCHS = {"radgenome": 10, "ctrg": 20}
ALIGN_EPOCHS = 10


def choose(runs: list[Path], out: Path) -> dict:
    rows = []
    for run in runs:
        metrics = json.loads((run / "train_metrics.json").read_text())
        rows.append({"run": str(run), **{k: metrics[k] for k in ("new_learning_rate", "learning_rate", "best_epoch",
                                                                 "best_dev_loss", "dev_loss", "decoder", "arm")}})
    best = min(rows, key=lambda r: r["best_dev_loss"])
    result = {"dataset": paths.DATASET, "rule": "lowest best-epoch dev token loss, seed 42", "rows": rows,
              "new_learning_rate": best["new_learning_rate"], "learning_rate": best["learning_rate"],
              "chosen_run": best["run"]}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    return result


SEEDS = (42, 7, 123)


def train_run(seed: int, new_lr: float, output: Path, extra: list[str]) -> None:
    if (output.parent / "train_metrics.json").is_file() and output.is_file():
        print(f"skip {output}: exists", flush=True)
        return
    nproc = int(os.environ.get("NPROC", "2"))
    command = [*shlex.split(os.environ.get("TORCHRUN", "torchrun")), "--standalone", f"--nproc_per_node={nproc}",
               "-m", "src.ecw.train", "--seed", str(seed), "--epochs", str(EPOCHS[paths.DATASET]),
               "--align-epochs", str(ALIGN_EPOCHS), "--batch-size", "16", "--accumulate", str(2 // nproc), "--learning-rate", f"{PRETRAINED_LR:g}",
               "--new-learning-rate", f"{new_lr:g}", "--output", str(output), *extra]
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)


def train_cell(cell: Path, output: str, extra: list[str]) -> dict:
    runs = []
    for lr in NEW_LR_GRID:
        run = cell / "grid" / f"lr{lr:g}" / "seed42"
        train_run(42, lr, run / "model.pt", extra)
        runs.append(run)
    recipe = choose(runs, cell / "recipe.json")
    for seed in SEEDS:
        target = Path(output.format(seed=seed))
        if seed == 42:
            target.parent.mkdir(parents=True, exist_ok=True)
            for name in ("model.pt", "train_metrics.json"):
                if not (target.parent / name).exists():
                    os.link(Path(recipe["chosen_run"]) / name, target.parent / name)
        else:
            train_run(seed, recipe["new_learning_rate"], target, extra)
    return recipe


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--cell", type=Path, required=True)
    t.add_argument("--output", required=True, help="checkpoint path template with {seed}")
    t.add_argument("extra", nargs=argparse.REMAINDER, help="after --: further src.ecw.train arguments")
    c = sub.add_parser("choose")
    c.add_argument("--runs", type=Path, nargs="+", required=True)
    c.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.command == "train":
        extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra
        r = train_cell(args.cell, args.output, extra)
        print(f"{args.cell}: new lr {r['new_learning_rate']:g}", flush=True)
    else:
        r = choose(args.runs, args.out)
        print(f"{r['new_learning_rate']:g} {r['chosen_run']}")


if __name__ == "__main__":
    main()
