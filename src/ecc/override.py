"""Decision override of the writer drafts, then ECC completion (CPU only, no model is loaded).

Starts from the writer's own narrative (field `narrative` of <WRITER>/decodes/seed<S>_<split>) and removes draft
sentences that disagree with the refined global decisions (CT_REFINED/<split>, or --refined), read with the ECC extractor:

  strict     drop a sentence that affirms a finding whose refined record is `absent`
  override   strict + drop a sentence that denies a finding whose refined record is `present`
             (completion then states that finding with its phrase-bank sentence)

A sentence that affirms or denies a finding whose refined record is `unknown` (the decision rule,
src.ecc.decision_rule) is dropped as well (counted as `unknown_silenced`): unknown findings are never stated. The
filtered draft is then completed (src.ecc.completion) with
the phrase bank and recase table; the consensus edit (`src.ecc.consensus apply`) follows as a separate step.

Output: <WRITER>/decodes/<prefix>_<variant>_seed<S>_<split>/{generations.json, filter_stats.json} (never overwritten);
filter_stats counts dropped sentences per reason and the correct statements removed along with a wrong one.

python -m src.ecc.override --prefix ecc --splits dev valid [--seeds 42 7 123] [--variants override] [--refined R]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.common import paths
from src.common import clinical_f1 as metric
from src.ecc.completion import complete_report, decision_row, negated_by_narrative
from src.ecc.phrases import load_bank, sentences
from src.ecw.recase import load_table

VARIANTS = ("strict", "override")


def global_states(records_root, volume: str) -> dict:
    states = {}
    for line in (records_root / f"{volume}.jsonl").read_text().splitlines():
        record = json.loads(line) if line.strip() else None
        if record and record.get("anatomy") is None:
            states[record["finding"]] = record["state"]
    return states


def filter_draft(narrative: str, states: dict, variant: str, stats: Counter) -> str:
    kept = []
    for sentence in sentences(narrative):
        affirmed = {lab for lab, v in metric.label_text(sentence).items() if v}
        denied = negated_by_narrative(sentence)
        wrong_affirm = {lab for lab in affirmed if states.get(lab) == "absent"}
        wrong_deny = {lab for lab in denied if states.get(lab) == "present"} if variant == "override" else set()
        stats["sentences"] += 1
        silenced = not (wrong_affirm or wrong_deny) and any(states.get(lab) == "unknown" for lab in affirmed | denied)
        if silenced:
            stats["dropped"] += 1
            stats["unknown_silenced"] += 1
            continue
        if not (wrong_affirm or wrong_deny):
            kept.append(sentence)
            continue
        stats["dropped"] += 1
        stats["dropped_affirms_absent"] += int(bool(wrong_affirm))
        stats["dropped_denies_present"] += int(bool(wrong_deny))
        stats["collateral_correct_affirmations"] += sum(1 for lab in affirmed if states.get(lab) == "present")
        stats["collateral_correct_denials"] += sum(1 for lab in denied if states.get(lab) == "absent")
    return " ".join(kept)


def run(split: str, seed: int, variant: str, prefix: str, bank, table, refined=None,
        source_name: str = "seed{seed}_{split}") -> None:
    decodes = paths.WRITER / "decodes"
    records_root = (refined or paths.CT_REFINED) / split
    source = decodes / source_name.format(seed=seed, split=split) / "generations.json"
    rows = json.loads(source.read_text())["generations"]
    missing = [r["volume"] for r in rows if "narrative" not in r]
    if missing:
        raise SystemExit(f"{source}: {len(missing)} rows without narrative, e.g. {missing[:3]}")
    name = f"{prefix}_{variant}_seed{seed}_{split}"
    out = decodes / name / "generations.json"
    if out.exists():
        raise SystemExit(f"exists, not overwritten: {out}")
    stats, changed, generations = Counter(), 0, []
    for r in rows:
        volume = r.get("evidence_source") or r["volume"].removesuffix(".nii.gz")
        kept = filter_draft(r["narrative"], global_states(records_root, volume), variant, stats)
        changed += int(kept != " ".join(sentences(r["narrative"])))
        text = complete_report(kept, decision_row(records_root, volume), table, bank)
        generations.append({"volume": r["volume"], "evidence_source": volume, "generated": text, "narrative": kept})
    out.parent.mkdir(parents=True, exist_ok=False)
    out.write_text(json.dumps({"run_id": name, "split": split, "source": str(source), "variant": variant,
                               "generations": generations}, indent=1) + "\n")
    summary = {**stats, "reports": len(rows), "reports_changed": changed,
               "dropped_per_report": stats["dropped"] / max(len(rows), 1)}
    (out.parent / "filter_stats.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"{paths.DATASET} {name}: {json.dumps(summary)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prefix", default="ecc", help="output name prefix")
    ap.add_argument("--splits", nargs="+", default=["dev", "valid"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123])
    ap.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    ap.add_argument("--refined", type=Path, default=None, help="decision records root with <split>/ (default: CT_REFINED)")
    ap.add_argument("--source", default="seed{seed}_{split}", help="draft decode name template ({seed}, {split})")
    a = ap.parse_args()
    bank, table = load_bank(paths.PHRASE_BANK), load_table(paths.RECASE_TABLE)
    for split in a.splits:
        for seed in a.seeds:
            for variant in a.variants:
                run(split, seed, variant, a.prefix, bank, table, a.refined, a.source)


if __name__ == "__main__":
    main()
