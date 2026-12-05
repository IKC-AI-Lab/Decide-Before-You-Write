"""Score two sets of decoded reports on the same volumes and test the difference, paired by volume.

For every seed, `--reference` (e.g. the reports written from ground-truth anatomy masks) and `--candidate` (e.g.
from predicted masks) are scored with the Reg2RG-protocol lexical metrics and the RadBERT clinical-efficacy
metrics (as in the final evaluation); the candidate minus reference BLEU-4 and CE macro-F1 get patient-clustered 95%
intervals (10,000 resamples), and the share of identical reports is counted.
  valid: reference text = Reg2RG's GT_combined_report; CE labels = official CT-RATE valid labels.
  dev:   reference text = region-combined RadGenome dev report; CE labels = official CT-RATE labels.
Input: generations.json per seed (--reference / --candidate SEED=PATH). Output: <out>/compare_<split>.json.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import time
from pathlib import Path

import numpy as np

from src.common import paths
from src.common import clinical_f1
from src.common.reports import load_region_combined, read_volume_list
from src.common.evaluation.generations import load_generations
from src.common.metrics import radbert_ce, reg2rg_protocol
from src.common.metrics.stats import (bootstrap_macro_delta_clustered, bootstrap_mean_delta_clustered, macro_micro,
                                 patient_groups)

KEYS = ("BL1", "BL2", "BL3", "BL4", "MTR", "RGL", "CIDEr")


def references(split: str) -> tuple[list[str], list[str]]:
    """(volume ids, reference texts) of the split."""
    if split == "valid":
        frame = reg2rg_protocol.load_fixture()
        return ([str(a).strip().removesuffix(".nii.gz") for a in frame["AccNum"]],
                [str(t) for t in frame["GT_combined_report"]])
    volumes = sorted(v.removesuffix(".nii.gz") for v in read_volume_list(paths.SPLITS / "dev_volumes.txt"))
    combined = load_region_combined(paths.reports_csv("dev"), volumes)
    return volumes, [combined[v] for v in volumes]


def project_labels(texts: list[str]) -> np.ndarray:
    return np.array([[clinical_f1.label_text(t)[label] for label in clinical_f1.LABELS] for t in texts])


def mean_sd(values: list[float]) -> list[float]:
    return [float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True, choices=("valid", "dev"))
    parser.add_argument("--reference", action="append", required=True, metavar="SEED=PATH")
    parser.add_argument("--candidate", action="append", required=True, metavar="SEED=PATH")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, default=paths.WORK_ROOT / "cache" / "eval_env")
    parser.add_argument("--ce-threads", type=int, default=min(32, os.cpu_count() or 1))
    args = parser.parse_args()

    volumes, refs = references(args.split)
    systems: dict[str, list[str]] = {}
    for role, specs in (("reference", args.reference), ("candidate", args.candidate)):
        for spec in specs:
            seed, path = spec.split("=", 1)
            systems[f"{role}_seed{seed}"] = load_generations(path, volumes)
    seeds = sorted({int(s.split("seed")[1]) for s in systems})
    groups = patient_groups(volumes)
    print(f"{args.split}: {len(volumes)} volumes, {groups.max() + 1} patients, systems {list(systems)}", flush=True)

    cache = args.cache_root / f"compare_{int(time.time())}_{os.getpid()}"
    jobs = [{"name": n, "hyps": t, "refs": refs, "cache": str(cache)} for n, t in systems.items()]
    try:
        with mp.get_context("spawn").Pool(min(len(jobs), 8)) as pool:
            lexical = {n: (s, np.asarray(p)) for n, s, p, _ in pool.map(reg2rg_protocol.score_pinned, jobs)}
    finally:
        shutil.rmtree(cache, ignore_errors=True)

    model = radbert_ce.load_model("cpu")
    official = radbert_ce.official_labels(volumes, args.split).astype(int)
    reference_labels = radbert_ce.predict(refs, model, threads=args.ce_threads)[0].astype(int)
    truth_project = project_labels(refs)
    said, result = {}, {"split": args.split, "volumes": len(volumes), "patients": int(groups.max() + 1),
                        "systems": {}, "paired": {}}
    for name, texts in systems.items():
        said[name] = radbert_ce.predict(texts, model, threads=args.ce_threads)[0].astype(int)
        official_scores = radbert_ce.f1_scores(official, said[name])
        reference_scores = radbert_ce.f1_scores(reference_labels, said[name])
        tp = int(((reference_labels == 1) & (said[name] == 1)).sum())
        precision, recall = tp / max(int(said[name].sum()), 1), tp / max(int(reference_labels.sum()), 1)
        project_macro, _ = macro_micro(truth_project, project_labels(texts))
        result["systems"][name] = {
            "lexical": {k: float(lexical[name][0][k]) for k in KEYS},
            "ce_ref_micro": {"precision": precision, "recall": recall,
                             "f1": 0.0 if tp == 0 else 2 * precision * recall / (precision + recall)},
            "ce_ref_macro_f1": reference_scores["macro_f1"],
            "ce_official_macro_f1": official_scores["macro_f1"], "ce_official_micro_f1": official_scores["micro_f1"],
            "project_macro_f1": project_macro, "distinct_reports": len(set(texts)),
            "mean_words": float(np.mean([len(t.split()) for t in texts]))}

    for seed in seeds:
        ref, cand = f"reference_seed{seed}", f"candidate_seed{seed}"
        lo, hi = bootstrap_mean_delta_clustered(lexical[cand][1], lexical[ref][1], groups)
        clo, chi = bootstrap_macro_delta_clustered(official, said[cand], said[ref], groups)
        result["paired"][f"seed{seed}"] = {
            "identical_reports": float(np.mean([a == b for a, b in zip(systems[cand], systems[ref])])),
            "bl4_delta": 100 * float(lexical[cand][1].mean() - lexical[ref][1].mean()), "bl4_ci95": [100 * lo, 100 * hi],
            "ce_macro_delta": result["systems"][cand]["ce_official_macro_f1"] - result["systems"][ref]["ce_official_macro_f1"],
            "ce_macro_ci95": [clo, chi]}
    result["summary"] = {role: {
        **{k: mean_sd([result["systems"][f"{role}_seed{s}"]["lexical"][k] for s in seeds]) for k in KEYS},
        "CE_ref_F1": mean_sd([result["systems"][f"{role}_seed{s}"]["ce_ref_micro"]["f1"] for s in seeds]),
        "CE_off_macro": mean_sd([result["systems"][f"{role}_seed{s}"]["ce_official_macro_f1"] for s in seeds]),
        "project_macro": mean_sd([result["systems"][f"{role}_seed{s}"]["project_macro_f1"] for s in seeds]),
        "distinct": mean_sd([result["systems"][f"{role}_seed{s}"]["distinct_reports"] for s in seeds])}
        for role in ("reference", "candidate")}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / paths.result_name(f"compare_{args.split}.json")).write_text(json.dumps(result, indent=1) + "\n")
    for role, summary in result["summary"].items():
        print(role, {k: [round(v[0], 3), round(v[1], 3)] for k, v in summary.items()}, flush=True)
    for seed, paired in result["paired"].items():
        print(seed, json.dumps(paired), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
