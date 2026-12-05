"""Choose the writer's decoding on the development split (the decoding choice on dev) and write
<WRITER>/decode_config.json.

Candidates and rule are fixed before scoring and are the same for every dataset:
  candidates  (num_beams, length_penalty) in CANDIDATES (greedy first)
  rule        the candidate with the highest dev BLEU-4 (mean over the three seeds) whose dev CE macro-F1 (RadBERT,
              against the labels of the dev reference) is not below greedy's by more than CE_MARGIN; greedy if none.

    python -m src.ecw.select_decoding        # decodes the dev split with every candidate (stage 14)

Decodes go to <WRITER>/decodes/select_b<beams>_lp<penalty>_seed<S>_dev; the test split is never read.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

from src.common import paths

CANDIDATES = [(1, 1.0), (3, 1.0), (3, 2.0), (5, 2.0)]
CE_MARGIN = 0.01
SEEDS = (42, 7, 123)


def name(beams: int, penalty: float, seed: int) -> str:
    return f"select_b{beams}_lp{penalty:g}_seed{seed}_dev"


def decode(beams: int, penalty: float, seed: int) -> None:
    out = paths.WRITER / "decodes" / name(beams, penalty, seed) / "generations.json"
    if out.is_file():
        return
    nproc = os.environ.get("NPROC", "2")
    subprocess.run([os.environ.get("TORCHRUN", "torchrun"), "--standalone", f"--nproc_per_node={nproc}", "-m", "src.ecw.decode",
                    "--seed", str(seed), "--split", "dev", "--name", name(beams, penalty, seed),
                    "--num-beams", str(beams), "--length-penalty", str(penalty), "--batch-size", str(32 // int(nproc))],
                   check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(paths.DECODE_CONFIG))
    args = parser.parse_args()
    from src.common.evaluation.compare_decodes import references
    from src.common.evaluation.generations import load_generations
    from src.common.metrics import radbert_ce, reg2rg_protocol
    from src.common.metrics.stats import macro_micro

    volumes, refs = references("dev")
    model = radbert_ce.load_model("cpu")
    ref_lab = radbert_ce.predict(refs, model)[0].astype(int)
    table = {}
    for beams, penalty in CANDIDATES:
        bl4, ce = [], []
        for seed in SEEDS:
            decode(beams, penalty, seed)
            hyps = load_generations(paths.WRITER / "decodes" / name(beams, penalty, seed) / "generations.json", volumes)
            bl4.append(reg2rg_protocol.score(hyps, refs)["BL4"])
            ce.append(macro_micro(ref_lab, radbert_ce.predict(hyps, model)[0].astype(int))[0])
        table[f"{beams},{penalty:g}"] = {"num_beams": beams, "length_penalty": penalty, "BL4": float(np.mean(bl4)),
                                         "BL4_seeds": bl4, "CE_macro": float(np.mean(ce)), "CE_macro_seeds": ce}
        print(f"beams {beams} length_penalty {penalty:g}: dev BL-4 {np.mean(bl4):.2f}, CE macro {np.mean(ce):.3f}", flush=True)
    greedy = table[f"{CANDIDATES[0][0]},{CANDIDATES[0][1]:g}"]
    allowed = [c for c in table.values() if c["CE_macro"] >= greedy["CE_macro"] - CE_MARGIN]
    chosen = max(allowed, key=lambda c: c["BL4"])
    record = {"num_beams": chosen["num_beams"], "length_penalty": chosen["length_penalty"],
              "rule": f"highest dev BL-4 (mean of seeds {list(SEEDS)}) with dev CE macro-F1 >= greedy - {CE_MARGIN}",
              "candidates": table, "dev_volumes": len(volumes)}
    with open(args.output, "w") as handle:
        json.dump(record, handle, indent=1)
    print(f"chosen: num_beams {chosen['num_beams']}, length_penalty {chosen['length_penalty']:g} -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
