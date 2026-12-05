"""Score an ablation, seeds 42/7/123, dev and valid.

Designs:
  modules    (stage 20)  EDM evidence x ECW writer x ECC check, 2^3 = 8 rows;
             reference = all three on (the reported system) -> ablation.json / .md
  consensus  (stage 20)  the parts of the consensus edit (consensus edit and sentence reorder, src.ecc.consensus)
             on the reported writer: written report, neighbours only, without evidence locks, without length
             matching, without reorder, full edit (reference) -> consensus.json / .md
Reads <decodes>/<row folder>/generations.json. Per row and seed: Reg2RG-protocol lexical metrics and RadBERT clinical
efficacy, as in compare_decodes (valid reference = Reg2RG's GT_combined_report, dev reference = the region-combined dev
report): CE-F1 = micro-F1 of the labels RadBERT reads in the report against those it reads in the reference text;
CE_lab = macro- and micro-F1 against the dataset's official labels. Each row minus the reference row gets
patient-clustered 95% intervals (10,000 resamples) for BLEU-4, CE-F1 and CE_lab macro-F1, per seed; in the modules
design the rows that add one module to BASE also get them against BASE, each unit gets its main effect (on minus off,
mean over the 4 settings of the other units) and each pair of units its interaction. With `--green` (valid only), each
row also gets GREEN (StanfordAIMI/GREEN-RadLlama2-7b, stage 18's scorer; <green>/green_<row>_seed<S>.json) with the
same intervals and effects. The modules design also scores ECC's decisions on each split against the dataset labels:
EDM's evidence (rows with EDM) and the linear probe (rows without EDM). `--from-json` rewrites the .md.
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import shutil
import time
from pathlib import Path

import numpy as np

from src.common import paths
from src.common.evaluation.compare_decodes import KEYS, mean_sd, references
from src.common.evaluation.generations import load_generations
from src.common.metrics import radbert_ce, reg2rg_protocol
from src.common.metrics.stats import (bootstrap_macro_delta_clustered, bootstrap_mean_delta_clustered,
                                 bootstrap_micro_delta_clustered, patient_groups)

SEEDS = (42, 7, 123)
COMMON_NOTES = [
    "- valid = the test split; the reference text and the CE_lab labels are those of the dataset",
]
MODULE_UNITS = ("EDM", "ECW", "ECC")
UNIT_LABELS = {"EDM": "EDM", "ECW": "ECW", "ECC": "ECC"}
SINGLE_ADDS = ("ECC", "ECW", "EDM")    # rows 2, 3, 5 against BASE
MODULES = {
    "title": "Module ablation: a base encoder-decoder with EDM, ECW and ECC swapped in",
    "intro": "Rows in binary order of (EDM, ECW, ECC). Row 1 (BASE) is an encoder-decoder trained from scratch: a 3D "
             "ResNet-18 encoder (one global token) and a 4-layer Transformer decoder with cross-attention over a "
             "word-level vocabulary (width 512, 8 heads, feed-forward 2048, learned positions). EDM replaces the "
             "encoder, ECW the decoder, and ECC is added on top; row 8 is the reported system.",
    "notes": [
        "- EDM off: the 3D ResNet-18 reads the CT volume (96x192x192, one 512-d global vector). EDM on: the decoder "
        "reads EDM's output, the CT-only evidence records (25 records on the predicted anatomy), their verbalised form, "
        "the report-mined findings and the retrieved exemplar.",
        "- ECW off: the word-level Transformer decoder (lowercased words and punctuation seen at least twice in the "
        "train reports, reports cut to 160 tokens, greedy decoding, the decoded text used as it is), trained for 20 "
        "epochs (AdamW at 2e-4 with a one-epoch warmup and cosine decay, effective batch 32), best epoch by the BLEU-4 "
        "of its dev reports. ECW on: the BioGPT writer (347M, pretrained), which reads its input as a prefix; with EDM "
        "off it reads the CT volume through its own 3D ResNet-18, trained with it from scratch, with the recipe search "
        "of the final writer (src.ecw.recipe): new weights at the dev-chosen rate of the same grid, pretrained BioGPT "
        "weights at 5e-5, 10 alignment epochs training only the new weights, then the joint epochs, best joint epoch on "
        "the dev loss; effective batch 32.",
        "- ECC off: the writer's draft R0 is the output. ECC on, as in the final system: the override filter of the "
        "draft against the decisions, the evidence-consistency filter, completion, then the evidence-locked consensus "
        "edit of the draft (neighbour reports found from the image, the evidence and the draft's own text; without "
        "neighbour sentences that contain a digit, the setting chosen on dev for the final system). Without EDM, ECC's decisions come "
        "from a linear probe on the frozen base encoder (logistic regression on train, Platt-calibrated, F1 "
        "thresholds on dev), and the edit picks its neighbour reports with those probabilities.",
    ]}
CONSENSUS_UNITS = ("Writer", "Edit", "Locks", "Length", "Reorder")
CONSENSUS_ROWS = [
    ("written", (1, 0, 0, 0, 0), "final_override_seed{seed}_{split}"),
    ("neighbours_only", (0, 1, 1, 1, 1), "consensus_empty_seed{seed}_{split}"),
    ("no_locks", (1, 1, 0, 1, 1), "consensus_nolocks_seed{seed}_{split}"),
    ("no_length", (1, 1, 1, 0, 1), "consensus_nolength_seed{seed}_{split}"),
    ("no_reorder", (1, 1, 1, 1, 0), "consensus_noreorder_seed{seed}_{split}"),
    ("full", (1, 1, 1, 1, 1), "final_seed{seed}_{split}"),
]
CONSENSUS = {
    "title": "Consensus-edit ablation (Writer = start from the written report, otherwise from an empty report; Edit = "
             "consensus edit towards the K nearest training reports; Locks = evidence locks; Length = length-matched "
             "neighbours; Reorder = sentence reorder)",
    "intro": "Row 6 is the final system; row 1 is its checked and completed draft before the edit. K, the length "
             "weight and the "
             "reorder were chosen on dev with the full edit, so its dev row is optimistic; valid is the test split.",
    "notes": ["- Row 2 does not depend on the writer: its three seeds are the same reports, edited from an empty start "
              "with the neighbours and the evidence locks of each volume.",
              "- Rows 3-5 change one part of the full edit and keep the dev-chosen setting of the others."]}
OUTPUTS = {"modules": "ablation", "consensus": "consensus"}
TABLE_METRICS = (("BL-1", "BL1", 2), ("BL-2", "BL2", 2), ("BL-3", "BL3", 2), ("BL-4", "BL4", 2), ("METEOR", "MTR", 2),
                 ("ROUGE-L", "RGL", 2), ("CIDEr", "CIDEr", 2), ("CE-F1", "ce_f1", 3), ("CE_lab macro", "ce_lab_macro", 3),
                 ("CE_lab micro", "ce_lab_micro", 3), ("GREEN", "green", 3), ("Distinct reports", "distinct_reports", 0),
                 ("Words", "mean_words", 0))
DELTAS = (("BL-4", "bl4", 2), ("CE-F1", "ce_f1", 3), ("CE_lab macro", "ce_lab_macro", 3), ("GREEN", "green", 3))
EFFECT_METRICS = (("BL-4", "BL4", 2), ("METEOR", "MTR", 2), ("CE-F1", "ce_f1", 3), ("CE_lab macro", "ce_lab_macro", 3),
                  ("GREEN", "green", 3))
SPREAD = ("BL4", "ce_lab_macro", "green")   # table columns shown as mean ± sd
DECISION_SOURCES = (("EDM evidence (rows with EDM)", "CT_EVIDENCE"), ("linear probe (rows without EDM)", "probe"))


def cell_name(flags: dict) -> str:
    return f"edm{flags['EDM']}_ecw{flags['ECW']}"


def rows_of(design: str) -> list[dict]:
    """Rows of a design: name, unit flags and the decode folder template ({seed}, {split})."""
    if design == "consensus":
        return [{"name": name, "flags": dict(zip(CONSENSUS_UNITS, on)), "folder": folder}
                for name, on, folder in CONSENSUS_ROWS]
    rows = []
    for on in itertools.product((0, 1), repeat=len(MODULE_UNITS)):
        flags = dict(zip(MODULE_UNITS, on))
        name = f"{cell_name(flags)}_ecc{flags['ECC']}"
        rows.append({"name": name, "flags": flags, "folder": f"ablation_{name}_seed{{seed}}_{{split}}"})
    return rows


def reference_of(design: str) -> str:
    return rows_of(design)[-1]["name"]


def base_of(design: str) -> str | None:
    return rows_of(design)[0]["name"] if design == "modules" else None


def units_of(design: str) -> list[str]:
    return list(CONSENSUS_UNITS) if design == "consensus" else list(MODULE_UNITS)


def _paired(lexical: dict, said: dict, ref_labels, official, per_system: dict, groups, green: dict, a, b) -> dict:
    lo, hi = bootstrap_mean_delta_clustered(lexical[a][1], lexical[b][1], groups)
    flo, fhi = bootstrap_micro_delta_clustered(ref_labels, said[a], said[b], groups)
    mlo, mhi = bootstrap_macro_delta_clustered(official, said[a], said[b], groups)
    out = {"bl4_delta": 100 * float(lexical[a][1].mean() - lexical[b][1].mean()), "bl4_ci95": [100 * lo, 100 * hi],
           "ce_f1_delta": per_system[a]["ce_f1"] - per_system[b]["ce_f1"], "ce_f1_ci95": [flo, fhi],
           "ce_lab_macro_delta": per_system[a]["ce_lab_macro"] - per_system[b]["ce_lab_macro"],
           "ce_lab_macro_ci95": [mlo, mhi]}
    if green:
        glo, ghi = bootstrap_mean_delta_clustered(green[a], green[b], groups)
        out |= {"green_delta": float(green[a].mean() - green[b].mean()), "green_ci95": [glo, ghi]}
    return out


def load_green(root: Path | None, rows_spec: list, volumes: list) -> dict:
    """{(row, seed): per-volume GREEN in the order of `volumes`}, or {} unless every row and seed has its file."""
    files = {(r["name"], s): root / f"green_{r['name']}_seed{s}.json" for r in rows_spec for s in SEEDS} if root else {}
    if not files or not all(f.is_file() for f in files.values()):
        return {}
    out = {}
    for key, f in files.items():
        table = {r["volume"]: r["green"] for r in json.loads(f.read_text())["rows"]}
        out[key] = np.array([table[v] for v in volumes], float)
    return out


def decision_quality(split: str) -> dict:
    """ECC's global decisions against the dataset labels: macro-F1 of the stated present/absent, macro AUROC of the
    calibrated probability (findings with both classes) and present findings per volume, for EDM's evidence and the
    probe, on the volumes both cover."""
    from sklearn.metrics import f1_score, roc_auc_score
    roots = {"CT_EVIDENCE": paths.CT_EVIDENCE / split, "probe": paths.ABLATION / "vanilla" / "head" / split}
    if not all(r.is_dir() for r in roots.values()):
        return {}
    volumes = sorted(set.intersection(*({f.stem for f in r.glob("*.jsonl")} for r in roots.values())))
    truth = radbert_ce.official_labels(volumes, split).astype(int)
    out = {"volumes": len(volumes), "true_present_per_volume": float(truth.sum(1).mean())}
    for name, root in roots.items():
        state = np.zeros_like(truth)
        probability = np.zeros(truth.shape)
        for i, volume in enumerate(volumes):
            for line in (root / f"{volume}.jsonl").read_text().splitlines():
                r = json.loads(line)
                if r["anatomy"] is None and r["finding"] in radbert_ce.LABELS:
                    j = radbert_ce.LABELS.index(r["finding"])
                    state[i, j], probability[i, j] = r["state"] == "present", r["calibrated_probability"]
        both = [j for j in range(truth.shape[1]) if 0 < truth[:, j].sum() < len(truth)]
        out[name] = {"macro_f1": float(f1_score(truth, state, average="macro", zero_division=0)),
                     "macro_auroc": float(np.mean([roc_auc_score(truth[:, j], probability[:, j]) for j in both])),
                     "present_per_volume": float(state.sum(1).mean())}
    return out


def score_split(split: str, decodes: Path, cache_root: Path, threads: int, design: str = "modules",
                green_root: Path | None = None) -> dict:
    rows_spec, full, base = rows_of(design), reference_of(design), base_of(design)
    volumes, refs = references(split)
    systems = {}
    for row in rows_spec:
        for seed in SEEDS:
            path = decodes / row["folder"].format(seed=seed, split=split) / "generations.json"
            systems[(row["name"], seed)] = load_generations(path, volumes)
    groups = patient_groups(volumes)
    green = load_green(green_root, rows_spec, volumes) if split == "valid" else {}
    print(f"{split}: {len(volumes)} volumes, {len(systems)} systems, GREEN {'yes' if green else 'no'}", flush=True)

    cache = cache_root / f"{design}_{split}_{int(time.time())}_{os.getpid()}"
    keys = list(systems)
    jobs = [{"name": "|".join(map(str, k)), "hyps": systems[k], "refs": refs, "cache": str(cache)} for k in keys]
    try:
        with mp.get_context("spawn").Pool(8) as pool:
            scored = pool.map(reg2rg_protocol.score_pinned, jobs)
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    lexical = {k: (s, np.asarray(p)) for k, (_, s, p, _) in zip(keys, scored)}

    model = radbert_ce.load_model("cpu")
    official = radbert_ce.official_labels(volumes, split).astype(int)
    reference_labels = radbert_ce.predict(refs, model, threads=threads)[0].astype(int)
    said, per_system = {}, {}
    for key, texts in systems.items():
        said[key] = radbert_ce.predict(texts, model, threads=threads)[0].astype(int)
        tp = int(((reference_labels == 1) & (said[key] == 1)).sum())
        precision, recall = tp / max(int(said[key].sum()), 1), tp / max(int(reference_labels.sum()), 1)
        lab = radbert_ce.f1_scores(official, said[key])
        per_system[key] = {
            "lexical": {k: float(lexical[key][0][k]) for k in KEYS},
            "ce_f1": 0.0 if tp == 0 else 2 * precision * recall / (precision + recall),
            "ce_lab_macro": lab["macro_f1"], "ce_lab_micro": lab["micro_f1"],
            "distinct_reports": len(set(texts)), "mean_words": float(np.mean([len(t.split()) for t in texts])),
            "green": float(green[key].mean()) if green else None}
        print(split, key, round(per_system[key]["lexical"]["BL4"], 2), round(per_system[key]["ce_lab_macro"], 3),
              flush=True)

    singles = ({rows_spec[2 ** (len(MODULE_UNITS) - 1 - MODULE_UNITS.index(u))]["name"] for u in SINGLE_ADDS}
               if base else set())
    rows = {}
    for row in rows_spec:
        name = row["name"]
        runs = [per_system[(name, s)] for s in SEEDS]
        summary = {k: mean_sd([r["lexical"][k] for r in runs]) for k in KEYS}
        for k in ("ce_f1", "ce_lab_macro", "ce_lab_micro", "distinct_reports", "mean_words", "green"):
            summary[k] = mean_sd([r[k] for r in runs]) if runs[0].get(k) is not None else None
        args = (lexical, said, reference_labels, official, per_system, groups, green)
        vs_full = {f"seed{s}": _paired(*args, (name, s), (full, s)) for s in SEEDS} if name != full else {}
        vs_base = {f"seed{s}": _paired(*args, (name, s), (base, s)) for s in SEEDS} if name in singles else {}
        rows[name] = {**row["flags"], "summary": summary, "per_seed": {f"seed{s}": per_system[(name, s)] for s in SEEDS},
                      "vs_full": vs_full, **({"vs_base": vs_base} if vs_base else {})}
    out = {"design": design, "split": split, "volumes": len(volumes), "patients": int(groups.max() + 1),
           "reference": full, "base": base, "rows": rows}
    if design == "modules":
        out["decisions"] = decision_quality(split)
    return out


def _seed_value(run: dict, key: str) -> float:
    return run["lexical"][key] if key in KEYS else run.get(key)


def _metrics(rows: dict, metrics: tuple) -> list:
    """The metrics every row has (GREEN only where scored)."""
    first = next(iter(rows.values()))["per_seed"]["seed42"]
    return [m for m in metrics if _seed_value(first, m[1]) is not None]


def _value(rows: dict, flags: dict, units: list, key: str, seed: int) -> float:
    row = next(r for r in rows.values() if all(r[u] == flags[u] for u in units))
    return _seed_value(row["per_seed"][f"seed{seed}"], key)


def module_effects(rows: dict, units: list) -> dict:
    """Main effect of each unit: per seed, the mean over the settings of the other units of (on - off);
    -> {unit: {metric key: [delta per seed]}}."""
    effects, metrics = {}, _metrics(rows, EFFECT_METRICS)
    for unit in units:
        others = [u for u in units if u != unit]
        settings = [dict(zip(others, on)) for on in itertools.product((0, 1), repeat=len(others))]
        effects[unit] = {key: [float(np.mean([_value(rows, {**o, unit: 1}, units, key, s)
                                              - _value(rows, {**o, unit: 0}, units, key, s) for o in settings]))
                               for s in SEEDS] for _, key, _ in metrics}
    return effects


def interactions(rows: dict, units: list) -> dict:
    """Two-way interaction of each pair (u, v): per seed, the mean over the other units' settings of
    [effect of u with v on] - [effect of u with v off]; -> {"u x v": {metric key: [per seed]}}."""
    out, metrics = {}, _metrics(rows, EFFECT_METRICS)
    for u, v in itertools.combinations(units, 2):
        others = [w for w in units if w not in (u, v)]
        settings = [dict(zip(others, on)) for on in itertools.product((0, 1), repeat=len(others))]

        def effect(o, v_on, key, s):
            return (_value(rows, {**o, u: 1, v: v_on}, units, key, s)
                    - _value(rows, {**o, u: 0, v: v_on}, units, key, s))
        out[f"{u} x {v}"] = {key: [float(np.mean([effect(o, 1, key, s) - effect(o, 0, key, s) for o in settings]))
                                   for s in SEEDS] for _, key, _ in metrics}
    return out


def _delta_cell(paired: dict, key: str, digits: int) -> str:
    if not paired or f"{key}_delta" not in next(iter(paired.values())):
        return "—"
    values = [p[f"{key}_delta"] for p in paired.values()]
    excluded = sum(1 for p in paired.values() if p[f"{key}_ci95"][0] > 0 or p[f"{key}_ci95"][1] < 0)
    return f"{np.mean(values):+.{digits}f} ({excluded}/3)"


def _spread(values: list, digits: int) -> str:
    return f"{np.mean(values):+.{digits}f} ± {np.std(values, ddof=1):.{digits}f} ({sum(v > 0 for v in values)}/3)"


def markdown(result: dict, design: str = "modules") -> str:
    spec = CONSENSUS if design == "consensus" else MODULES
    units = units_of(design)
    out = [f"# {spec['title']}", "",
           f"{spec['intro']} CT-only input. Mean ± sd over seeds 42 / 7 / 123 (other columns: mean); "
           "Δ = row minus the reference row, mean over seeds, with the number of seeds whose patient-clustered 95% "
           f"interval excludes 0. Distinct reports = different reports among the split's volumes; Words = mean report "
           f"length. Raw numbers: `{paths.result_name(OUTPUTS[design] + '.json')}`.", ""]
    for split in ("valid", "dev"):
        if split not in result:
            continue
        rows = result[split]["rows"]
        table = _metrics(rows, TABLE_METRICS)
        deltas = [m for m in DELTAS if m[1] != "green" or ("GREEN", "green", 3) in table]
        out += [f"## {split} ({result[split]['volumes']} volumes)", "",
                "| # | " + " | ".join(UNIT_LABELS.get(u, u) for u in units) + " | "
                + " | ".join(name for name, _, _ in table) + " | "
                + " | ".join(f"Δ {name}" for name, _, _ in deltas) + " |",
                "|---|" + "---|" * (len(units) + len(table) + len(deltas))]
        for i, row in enumerate(rows.values(), 1):
            s = row["summary"]
            marks = " | ".join("✓" if row[u] else "–" for u in units)
            cells = [f"{s[k][0]:.{d}f}" + (f" ± {s[k][1]:.{d}f}" if k in SPREAD else "") for _, k, d in table]
            out.append(f"| {i} | {marks} | " + " | ".join(cells) + " | "
                       + " | ".join(_delta_cell(row["vs_full"], k, d) for _, k, d in deltas) + " |")
        out.append("")
        if design == "consensus":
            continue
        singles = [(n, r) for n, r in rows.items() if "vs_base" in r]
        if singles:
            out += [f"Adding one module to BASE ({split}): row minus row 1, mean over seeds (seeds whose interval "
                    "excludes 0).", "",
                    "| row | module added | " + " | ".join(f"Δ {name}" for name, _, _ in deltas) + " |",
                    "|---|---|" + "---|" * len(deltas)]
            for name, row in singles:
                index = list(rows).index(name) + 1
                added = next(u for u in units if row[u])
                out.append(f"| {index} | {UNIT_LABELS.get(added, added)} | "
                           + " | ".join(_delta_cell(row["vs_base"], k, d) for _, k, d in deltas) + " |")
            out.append("")
        effects, effect_metrics = module_effects(rows, units), _metrics(rows, EFFECT_METRICS)
        drop_rows = ", ".join(str(len(rows) - 2 ** i) for i in reversed(range(len(units))))
        out += [f"Main effects ({split}): unit on minus off, mean over the {2 ** (len(units) - 1)} settings of the other "
                "units; mean ± sd over seeds (seeds with a positive effect). Removing one unit from the full system is "
                f"the Δ column of rows {drop_rows}.", "",
                "| unit | " + " | ".join(f"Δ {name}" for name, _, _ in effect_metrics) + " |",
                "|---|" + "---|" * len(effect_metrics)]
        for unit in units:
            out.append(f"| {UNIT_LABELS.get(unit, unit)} | "
                       + " | ".join(_spread(effects[unit][key], d) for _, key, d in effect_metrics) + " |")
        pairs = interactions(rows, units)
        out += ["", f"Interactions ({split}): the effect of the first unit with the second on minus with it off, mean "
                "over the settings of the other units; mean ± sd over seeds (seeds with a positive value).", "",
                "| units | " + " | ".join(name for name, _, _ in effect_metrics) + " |",
                "|---|" + "---|" * len(effect_metrics)]
        for pair, values in pairs.items():
            u, v = pair.split(" x ")
            out.append(f"| {UNIT_LABELS.get(u, u)} × {UNIT_LABELS.get(v, v)} | "
                       + " | ".join(_spread(values[key], d) for _, key, d in effect_metrics) + " |")
        out.append("")
        q = result[split].get("decisions")
        if q:
            out += [f"ECC's decisions ({split}, {q['volumes']} volumes) against the dataset labels: macro-F1 of the "
                    "stated present/absent, macro AUROC of the calibrated probability, present findings per volume "
                    f"(dataset labels: {q['true_present_per_volume']:.2f}).", "",
                    "| decisions | macro-F1 | macro AUROC | present per volume |", "|---|---|---|---|"]
            for label, key in DECISION_SOURCES:
                out.append(f"| {label} | {q[key]['macro_f1']:.3f} | {q[key]['macro_auroc']:.3f} | "
                           f"{q[key]['present_per_volume']:.2f} |")
            out.append("")
    notes = spec["notes"] + COMMON_NOTES
    chosen = paths.WRITER / "consensus_config.json"
    if design == "consensus" and chosen.is_file() and json.loads(chosen.read_text())["length_weight"] == 0:
        notes.insert(len(spec["notes"]), "- Dev chose length weight 0, so the reported edit uses no length matching: the "
                     "no-length row is the full edit itself, and Length ✓ marks the dev-chosen (zero) weight.")
    out += ["Notes:", "", *notes, ""]
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--design", choices=tuple(OUTPUTS), default="modules")
    parser.add_argument("--decodes", type=Path, default=paths.WRITER / "decodes")
    parser.add_argument("--splits", default="dev,valid")
    parser.add_argument("--out", type=Path, default=paths.RESULTS / "ablation")
    parser.add_argument("--cache-root", type=Path, default=paths.WORK_ROOT / "cache" / "eval_env")
    parser.add_argument("--ce-threads", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument("--green", type=Path, help="green_<row>_seed<S>.json of every row on valid (modules design)")
    parser.add_argument("--from-json", action="store_true", help="rewrite the .md from the saved .json (no scoring)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    name = OUTPUTS[args.design]
    if args.from_json:
        result = json.loads((args.out / paths.result_name(f"{name}.json")).read_text())
    else:
        result = {split: score_split(split, args.decodes, args.cache_root, args.ce_threads, args.design, args.green)
                  for split in args.splits.split(",")}
        (args.out / paths.result_name(f"{name}.json")).write_text(json.dumps(result, indent=1) + "\n")
    (args.out / paths.result_name(f"{name}.md")).write_text(markdown(result, args.design) + "\n")
    print(markdown(result, args.design), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
