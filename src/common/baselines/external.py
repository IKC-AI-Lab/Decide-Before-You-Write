"""Predictions of a published generator as decode folders of this work root (<WORK_ROOT>/writer/decodes).

  <name>_valid            the predictions, with region-name prefixes "The region k is <name>:" removed
                          (Reg2RG: exactly as released)
  <name>_completed_valid  the same after ECC completion with the CT_REFINED decisions; the consensus edit
                          (`src.ecc.consensus apply --decode <name>_completed_valid --decisions ...`) then gives <name>+ECC

python -m src.common.baselines.external --reg2rg --name reg2rg   # Reg2RG's released file of the dataset (hash-checked)
python -m src.common.baselines.external --csv F --name diffvp    # a released CSV (DiffVP)
python -m src.common.baselines.external --name m3d               # <name>_valid already exists (src.common.baselines.m3d) -> completed only
"""
from __future__ import annotations

import argparse
import csv
import json
import re

from src.common import paths
from src.common.metrics.reg2rg_protocol import load_fixture
from src.ecc.completion import complete_report, decision_row
from src.ecc.phrases import load_bank
from src.ecw.recase import load_table

PREFIX = re.compile(r"The region \d+ is [^:]{1,40}:\s*")


def decode_dir(name: str):
    return paths.WRITER / "decodes" / name


def write(name: str, rows: list[dict], note: str) -> None:
    out = decode_dir(name)
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.mkdir(parents=True)
    (out / "generations.json").write_text(json.dumps({"run_id": name, "split": "valid", "note": note, "generations": rows}, indent=1))
    print(name, len(rows))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--csv", help="released predictions; omit when <name>_valid already exists")
    src.add_argument("--reg2rg", action="store_true", help="Reg2RG's released predictions (src.common.metrics.reg2rg_protocol)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--volume-col", default="AccNum")
    ap.add_argument("--text-col", default="Pred_combined_report")
    a = ap.parse_args()
    if a.csv or a.reg2rg:
        rows = []
        source = load_fixture().to_dict("records") if a.reg2rg else csv.DictReader(open(a.csv))
        for r in source:
            v = r[a.volume_col].replace(".nii.gz", "")
            t = r[a.text_col] if a.reg2rg else " ".join(PREFIX.sub("", r[a.text_col]).split())   # Reg2RG: as released
            rows.append({"volume": v, "evidence_source": v, "generated": t, "narrative": t})
        write(f"{a.name}_valid", rows, f"{a.name} released predictions" + ("" if a.reg2rg else ", region-name prefixes removed"))
    else:
        rows = json.loads((decode_dir(f"{a.name}_valid") / "generations.json").read_text())["generations"]
    table, bank = load_table(paths.RECASE_TABLE), load_bank(paths.PHRASE_BANK)
    root = paths.CT_REFINED / "valid"
    done = [dict(r, generated=complete_report(r["narrative"], decision_row(root, r["volume"]), table, bank)) for r in rows]
    write(f"{a.name}_completed_valid", done, f"{a.name} predictions + ECC completion with CT_REFINED decisions")


if __name__ == "__main__":
    main()
