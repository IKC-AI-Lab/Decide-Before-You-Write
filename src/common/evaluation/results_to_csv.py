"""Turn one dataset's result JSON (the layout stage 21 collects: edm/, ecc/, final/, ablation/, swap_eval/) into the plain
CSV tables shipped in results/<dataset>/.

    python -m src.common.evaluation.results_to_csv <json dir> <output dir>

Only reported numbers are written: per-sample rows (GREEN rows, GEM claims), training histories and run paths are left out.
CTRG file names carry a `_ctrg` suffix; it is ignored.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

SEEDS = ("42", "7", "123")
LEXICAL = {"BL1": "bleu1", "BL2": "bleu2", "BL3": "bleu3", "BL4": "bleu4", "MTR": "meteor", "RGL": "rouge_l", "CIDEr": "cider"}
SUMMARY = {**LEXICAL, "ce_f1": "ce_ref_micro_f1", "ce_lab_macro": "ce_lab_macro_f1", "ce_lab_micro": "ce_lab_micro_f1",
           "distinct_reports": "distinct_reports", "mean_words": "mean_words", "green": "green"}


def r(x):
    return "" if x is None else round(x, 4) if isinstance(x, float) else x


def write(path: Path, header: list[str], rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: r(v) for k, v in row.items()})
    print(f"{path}: {len(rows)} rows")


def find(src: Path, pattern: str) -> list[Path]:
    """Files matching the pattern with or without the dataset suffix (name.json or name_ctrg.json)."""
    stem, _, ext = pattern.rpartition(".")
    return sorted(set(src.glob(pattern)) | set(src.glob(f"{stem}_ctrg.{ext}")))


def load(src: Path, pattern: str) -> dict | None:
    files = find(src, pattern)
    return json.loads(files[0].read_text()) if files else None


def name_of(path: Path) -> str:
    return path.stem.removesuffix("_ctrg")


def ci(v):
    return (v or [None, None])[:2]


# ---------------------------------------------------------------- main comparisons (stage 17)
def system_row(name: str, seed: str, s: dict) -> dict:
    micro = s.get("ce_ref_micro", {})
    return dict(system=name, seed=seed, **{LEXICAL[k]: v for k, v in s.get("lexical", {}).items() if k in LEXICAL},
                ce_ref_micro_p=micro.get("precision"), ce_ref_micro_r=micro.get("recall"), ce_ref_micro_f1=micro.get("f1"),
                ce_ref_macro_f1=s.get("ce_ref_macro_f1"), ce_lab_macro_f1=s.get("ce_official_macro_f1"),
                ce_lab_micro_f1=s.get("ce_official_micro_f1"), project_macro_f1=s.get("project_macro_f1"),
                distinct_reports=s.get("distinct_reports"), mean_words=s.get("mean_words"))


METRICS = [*LEXICAL.values(), "ce_ref_micro_p", "ce_ref_micro_r", "ce_ref_micro_f1", "ce_ref_macro_f1", "ce_lab_macro_f1",
           "ce_lab_micro_f1", "project_macro_f1", "distinct_reports", "mean_words"]


def with_mean_sd(rows: list[dict], keys: list[str], base: dict) -> list[dict]:
    out = list(rows)
    if len(rows) > 1:
        for label, fn in (("mean", statistics.mean), ("sd", statistics.stdev)):
            agg = dict(base, seed=label)
            for k in keys:
                vals = [x[k] for x in rows if isinstance(x.get(k), (int, float))]
                agg[k] = fn(vals) if len(vals) == len(rows) else None
            out.append(agg)
    return out


def dedupe_seeds(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    """One row with an empty seed where every seed of a group has the same values (single-run baselines)."""
    out, groups = [], {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    for group in groups.values():
        values = [{k: v for k, v in x.items() if k != "seed"} for x in group]
        out += [dict(group[0], seed="")] if len(group) > 1 and all(v == values[0] for v in values) else group
    return out


def comparisons(src: Path, out: Path) -> None:
    systems, paired = {}, []
    for f in find(src / "final", "cmp_*/compare_valid.json") + find(src / "ablation", "cmp_*/compare_valid.json"):
        cand, ref = f.parent.name.removeprefix("cmp_").split("_vs_")
        c = json.loads(f.read_text())
        for key, s in c["systems"].items():
            role, seed = key.rsplit("_seed", 1)
            name = cand if role == "candidate" else ref
            row, known = system_row(name, seed, s), systems.setdefault(name, {}).get(seed)
            if known and known != row:
                raise SystemExit(f"{name} seed {seed}: different scores in {f}")
            systems[name][seed] = row
        for seed in SEEDS:
            p = c.get("paired", {}).get(f"seed{seed}")
            if p:
                (bl, bh), (cl, ch) = ci(p.get("bl4_ci95")), ci(p.get("ce_macro_ci95"))
                paired.append(dict(candidate=cand, reference=ref, seed=seed, identical_reports=p.get("identical_reports"),
                                   bleu4_delta=p.get("bl4_delta"), bleu4_ci_low=bl, bleu4_ci_high=bh,
                                   ce_lab_macro_f1_delta=p.get("ce_macro_delta"), ce_lab_macro_f1_ci_low=cl,
                                   ce_lab_macro_f1_ci_high=ch))
    paired = dedupe_seeds(paired, ("candidate", "reference"))
    rows = []
    for name, per_seed in systems.items():
        seeds = [per_seed[s] for s in SEEDS if s in per_seed]
        same = all({k: v for k, v in x.items() if k != "seed"} == {k: v for k, v in seeds[0].items() if k != "seed"} for x in seeds)
        rows += [dict(seeds[0], seed="")] if same else with_mean_sd(seeds, METRICS, {"system": name})
    write(out / "metrics.csv", ["system", "seed", *METRICS], rows)
    write(out / "paired_tests.csv", ["candidate", "reference", "seed", "identical_reports", "bleu4_delta", "bleu4_ci_low",
                                     "bleu4_ci_high", "ce_lab_macro_f1_delta", "ce_lab_macro_f1_ci_low",
                                     "ce_lab_macro_f1_ci_high"], paired)


# ---------------------------------------------------------------- safety, gate, LLM metrics, Holm (stages 15-18)
def safety_gate(src: Path, out: Path) -> None:
    rows = []
    for d in (load(src / "final", "safety.json"), load(src / "ablation", "safety_norefine.json")):
        for name, v in (d or {}).get("systems", {}).items():
            if not any(x["system"] == name for x in rows):
                rows.append(dict(system=name, **v))
    write(out / "safety.csv", ["system", "false_stated", "false_denied", "total", "precision", "recall", "micro_f1", "reports"], rows)

    g = load(src / "ecc", "gate_selection.json")
    if g:
        chosen = g["choice"]["name"]
        write(out / "gate_selection_dev.csv", ["name", "source", "tau", "false_stated_drop", "ce_lab", "delta_ce_lab",
                                               "delta_bl4_seed42", "precision", "recall", "fewer_false_findings",
                                               "useful_flags", "chosen"],
              [dict(x, chosen=int(x["name"] == chosen)) for x in g["rows"]])
    c = load(src / "final", "gate_curve.json")
    if c:
        marked = {m["tau"] for m in c.get("marked", [])}
        write(out / "gate_curve.csv", ["tau", "kept", "precision", "recall", "marked"],
              [dict(x, marked=int(x["tau"] in marked)) for x in c["curve"]])


def llm_metrics(src: Path, out: Path) -> None:
    rows = []
    for f in find(src / "final", "green/green_*.json") + find(src / "ablation", "green/green_*.json"):
        d = json.loads(f.read_text())
        system, _, seed = d["system"].rpartition("_seed")
        if not system:
            system, seed = d["system"], ""
        rows.append(dict(part=f.parent.parent.name, system=system, seed=seed, green=d.get("mean_native"), reports=d.get("n"),
                         unparsed=d.get("unparsed")))
    write(out / "green.csv", ["part", "system", "seed", "green", "reports", "unparsed"], rows)

    rows = []
    for f in find(src / "final", "green_*_vs_*.json"):
        d = json.loads(f.read_text())
        a, b = name_of(f).removeprefix("green_").split("_vs_")
        for metric in ("green", "significant_errors"):
            v = d.get(metric) or {}
            lo, hi = ci(v.get("ci95"))
            rows.append(dict(candidate=a, reference=b, metric=metric, volumes=d.get("volumes"), candidate_value=v.get("a"),
                             reference_value=v.get("b"), delta=v.get("delta"), ci_low=lo, ci_high=hi, p=v.get("p")))
    write(out / "green_tests.csv", ["candidate", "reference", "metric", "volumes", "candidate_value", "reference_value",
                                    "delta", "ci_low", "ci_high", "p"], rows)

    t = load(src / "final", "green_types.json")
    if t:
        keys = list(next(iter(t.values())))
        write(out / "green_error_types.csv", ["system", *keys], [dict(system=k, **v) for k, v in t.items()])

    rs = load(src / "final", "ratescore/ratescore_empty_report_summary.json")
    if rs:
        write(out / "ratescore.csv", ["system", "reports", "mean_native_empty_rule", "mean_empty0", "empty_hypotheses",
                                      "nonblank_no_sentence_fallbacks"],
              [dict(system=k, **v) for k, v in rs["per_system"].items()])
    rows = []
    for f in find(src / "final", "ratescore/ratescore_*_vs_*.json"):
        a, b = name_of(f).removeprefix("ratescore_").split("_vs_")
        for seed, v in json.loads(f.read_text()).items():
            lo, hi = ci(v.get("ci95"))
            rows.append(dict(candidate=a, reference=b, seed=seed.removeprefix("seed"), delta=v.get("delta"), ci_low=lo, ci_high=hi))
    write(out / "ratescore_tests.csv", ["candidate", "reference", "seed", "delta", "ci_low", "ci_high"], rows)

    h = load(src / "final", "holm.json")
    if h:
        rows = []
        for test, v in h["tests"].items():
            contrast, _, metric = test.rpartition("-")
            a, _, b = contrast.partition("-")
            lo, hi = ci(v.get("ci95"))
            adj = h.get("holm", {}).get(test, {})
            rows.append(dict(candidate=a, reference=b, metric=metric, candidate_value=v.get("a"), reference_value=v.get("b"),
                             delta=v.get("delta"), ci_low=lo, ci_high=hi, p=v.get("p"), p_holm=adj.get("p_holm"),
                             reject=None if "reject" not in adj else int(adj["reject"]), in_family=int(test in h.get("family", []))))
        write(out / "holm_tests.csv", ["candidate", "reference", "metric", "candidate_value", "reference_value", "delta",
                                       "ci_low", "ci_high", "p", "p_holm", "reject", "in_family"], rows)


# ---------------------------------------------------------------- GEM risk flags (stage 19)
def gem_flags(src: Path, out: Path) -> None:
    th, res = load(src / "final", "gem_flags/threshold.json"), load(src / "final", "gem_flags/result_valid.json")
    rows = []
    if th:
        rows.append(dict(split="dev", rule="risk", theta=th.get("theta"), **th["dev"]))
    if res:
        for rule in ("label_rule", "risk_rule"):
            if rule in res:
                rows.append(dict(split="valid", rule=rule.removesuffix("_rule"), theta=res.get("theta"), **res[rule]))
    write(out / "gem_flags.csv", ["split", "rule", "theta", "claims", "flagged", "base_rate", "sensitivity", "specificity",
                                  "ppv", "ppv_over_base"], rows)


# ---------------------------------------------------------------- ablations and swap test (stages 17, 20)
def ablation_rows(base: dict, v: dict) -> list[dict]:
    rows = []
    for seed in SEEDS:
        x = v.get("per_seed", {}).get(f"seed{seed}")
        if x:
            rows.append(dict(base, seed=seed, **{LEXICAL[k]: y for k, y in x["lexical"].items() if k in LEXICAL},
                             **{SUMMARY[k]: x.get(k) for k in SUMMARY if k not in LEXICAL}))
    for i, label in enumerate(("mean", "sd")):
        rows.append(dict(base, seed=label, **{SUMMARY[k]: (m[i] if m else None) for k, m in v.get("summary", {}).items() if k in SUMMARY}))
    return rows


def ablations(src: Path, out: Path) -> None:
    metrics = list(dict.fromkeys(SUMMARY.values()))
    abl = load(src / "ablation", "ablation.json")
    if abl:
        rows, dec = [], []
        for split, block in abl.items():
            for key, v in block["rows"].items():
                rows += ablation_rows(dict(row=key, split=split, EDM=v["EDM"], ECW=v["ECW"], ECC=v["ECC"]), v)
            for source, d in (block.get("decisions") or {}).items():
                if isinstance(d, dict):
                    dec.append(dict(split=split, source=source, **d))
        write(out / "ablation_modules.csv", ["row", "split", "EDM", "ECW", "ECC", "seed", *metrics], rows)
        write(out / "evidence_decisions.csv", ["split", "source", "macro_f1", "macro_auroc", "present_per_volume"], dec)
    cons = load(src / "ablation", "consensus.json")
    if cons:
        rows = []
        for split, block in cons.items():
            for key, v in block["rows"].items():
                rows += ablation_rows(dict(variant=key, split=split, writer=v["Writer"], edit=v["Edit"], locks=v["Locks"],
                                           length=v["Length"], reorder=v["Reorder"]), v)
        write(out / "ablation_consensus.csv", ["variant", "split", "writer", "edit", "locks", "length", "reorder", "seed",
                                               *metrics], rows)

    rows = []
    for seed in SEEDS:
        sw = load(src / "swap_eval" / f"seed{seed}", "swap_eval.json")
        if not sw:
            continue
        for arm, v in sw["arms"].items():
            off = v.get("ce_official", {})
            rows.append(dict(seed=seed, arm=arm, **{LEXICAL[k]: x for k, x in v["lexical"].items() if k in LEXICAL},
                             bleu4_full_reference=v.get("bl4_full_reference"), clinical_macro_f1=v.get("clinical_macro_f1"),
                             clinical_micro_f1=v.get("clinical_micro_f1"), ce_lab_macro_f1=off.get("macro_f1"),
                             ce_lab_micro_f1=off.get("micro_f1"), distinct_reports=v.get("distinct_reports"),
                             positives_per_volume=v.get("positives_per_volume"), mean_words=v.get("mean_words")))
        d = sw["swapped_minus_matched"]
        rows.append(dict(seed=seed, arm="swapped_minus_matched", bleu4=d.get("bl4_delta"),
                         bleu4_full_reference=d.get("bl4_full_reference_delta"),
                         clinical_macro_f1=d.get("clinical_macro_f1_delta"), ce_lab_macro_f1=d.get("ce_macro_f1_delta")))
    write(out / "swap_test.csv", ["seed", "arm", *LEXICAL.values(), "bleu4_full_reference", "clinical_macro_f1",
                                  "clinical_micro_f1", "ce_lab_macro_f1", "ce_lab_micro_f1", "distinct_reports",
                                  "positives_per_volume", "mean_words"], rows)


# ---------------------------------------------------------------- EDM (stages 07-11)
def edm(src: Path, out: Path) -> None:
    rows = []
    for model in ("encoder", "region_encoder", "anatomy_readout"):
        d = load(src / "edm", f"{model}_metrics.json")
        if d:
            hist = d.get("history", [])
            best = max(hist, key=lambda h: h.get("macro_auroc", float("-inf"))) if hist else {}
            rows.append(dict(model=model, n_train=d.get("n_train"), n_dev=d.get("n_dev"), best_epoch=d.get("best_epoch", best.get("epoch")),
                             dev_macro_auroc=d.get("best_macro_auroc", best.get("macro_auroc")),
                             dev_brier_micro=best.get("brier_micro")))
    write(out / "edm_training.csv", ["model", "n_train", "n_dev", "best_epoch", "dev_macro_auroc", "dev_brier_micro"], rows)

    rows = []
    for split in ("dev", "valid"):
        d = load(src / "edm", f"anatomy_head_metrics_{split}.json")
        if not d:
            continue
        rows.append(dict(split=split, level="fine_195", region="macro", dice=d.get("fine_195_dice_macro"), mae=d.get("fine_195_mae"),
                         volumes=d.get("volumes")))
        rows.append(dict(split=split, level="coarse", region="macro", dice=d.get("coarse_dice_macro"), mae=d.get("coarse_mae"),
                         volumes=d.get("volumes")))
        rows += [dict(split=split, level="coarse", region=k, **v) for k, v in d.get("coarse", {}).items()]
        rows += [dict(split=split, level="fine_195", region=v["anatomy"], dice=v.get("dice"), mae=v.get("mae"), volumes=v.get("volumes"))
                 for v in d.get("per_anatomy", [])]
    write(out / "anatomy_head.csv", ["split", "level", "region", "dice", "mae", "volumes"], rows)

    cal = load(src / "edm", "calibration.json")
    if cal:
        write(out / "calibration.csv", ["finding", "scale", "shift"],
              [dict(finding=k, **v) for k, v in cal.get("parameters", {}).items()])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for part in (comparisons, safety_gate, llm_metrics, gem_flags, ablations, edm):
        part(args.src, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
