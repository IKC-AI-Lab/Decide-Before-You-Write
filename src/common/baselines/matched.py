"""Writer-free narratives for the writer contrasts (matched template+edit arm, matched retrieval+ECC arm), on the same
decision roots as the system they are compared
with (CPU only, no model is loaded). The consensus edit (`src.ecc.consensus apply --decisions D --no-numbers`)
follows as a separate step, exactly as for the system, so the two arms differ only in where the narrative comes from.

  template   no narrative: the report is the ECC completion of the decisions alone (phrase bank + recase table)
  retrieval  the top-ranked training report of the edit's own neighbour space (presents = the decisions' present
             findings; dev/valid queries are never in the training space), filtered against the refined states as
             the writer draft is (src.ecc.override, variant override), then completed

Output: <WRITER>/decodes/<prefix>_<kind>_<split>/generations.json (never overwritten).

python -m src.common.baselines.matched --kind template retrieval --splits valid [--refined R --decisions D] [--prefix base]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.common import paths
from src.ecc import consensus
from src.ecc.completion import complete_report, decision_row
from src.ecc.override import filter_draft, global_states
from src.ecc.phrases import load_bank
from src.ecw.recase import load_table

KINDS = ("template", "retrieval")


def volumes(records_root: Path) -> list[str]:
    return sorted(p.stem for p in records_root.glob("*.jsonl"))


def narratives(kind: str, split: str, vols: list[str], refined: Path, decisions: Path, stats: Counter) -> list[str]:
    if kind == "template":
        return ["" for _ in vols]
    chosen = json.loads(consensus.CONFIG.read_text())
    presents = [consensus.present_findings(split, v, decisions / split) for v in vols]
    near = consensus.neighbours(split, vols, 1, chosen["length_weight"], presents=presents,
                                label_weight=float(chosen.get("label_weight", 0.0)))
    return [filter_draft(nb[0], global_states(refined / split, v), "override", stats) for v, nb in zip(vols, near)]


def run(kind: str, split: str, prefix: str, refined: Path, decisions: Path, bank, table) -> None:
    name = f"{prefix}_{kind}_{split}"
    out = paths.WRITER / "decodes" / name / "generations.json"
    if out.exists():
        raise SystemExit(f"exists, not overwritten: {out}")
    vols, stats = volumes(decisions / split), Counter()
    texts = narratives(kind, split, vols, refined, decisions, stats)
    rows = [{"volume": v, "evidence_source": v, "narrative": t,
             "generated": complete_report(t, decision_row(refined / split, v), table, bank)} for v, t in zip(vols, texts)]
    out.parent.mkdir(parents=True)
    out.write_text(json.dumps({"run_id": name, "split": split, "kind": kind, "refined": str(refined),
                               "decisions": str(decisions), "filter_stats": dict(stats), "generations": rows},
                              indent=1) + "\n")
    print(f"{paths.DATASET} {name}: {len(rows)} reports {dict(stats)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kind", nargs="+", choices=KINDS, default=list(KINDS))
    ap.add_argument("--splits", nargs="+", default=["valid"])
    ap.add_argument("--refined", type=Path, default=None, help="refined records root with <split>/ (default: CT_REFINED)")
    ap.add_argument("--decisions", type=Path, default=None, help="decisions root with <split>/ (default: CT_EVIDENCE)")
    ap.add_argument("--prefix", default="base")
    a = ap.parse_args()
    bank, table = load_bank(paths.PHRASE_BANK), load_table(paths.RECASE_TABLE)
    for split in a.splits:
        for kind in a.kind:
            run(kind, split, a.prefix, a.refined or paths.CT_REFINED, a.decisions or paths.CT_EVIDENCE, bank, table)


if __name__ == "__main__":
    main()
