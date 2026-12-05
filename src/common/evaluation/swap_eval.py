"""Dev evidence-swap test: does the writer use the evidence it is given?

Compares the dev reports decoded with the volume's own evidence (matched) against the same decode with
the evidence shuffled across volumes (swapped; a derangement). A writer that reads the evidence must lose
clinical content when the evidence is wrong. For each arm:
  * Reg2RG-protocol lexical scores against the region-combined reference built from the dev region reports,
    plus BLEU-4 against the full report;
  * project clinical macro/micro F1 against the full reports' labels (src.common.clinical_f1);
  * CE macro/micro F1 (RadBERT) against the official CT-RATE labels, per label;
  * distinct reports, positives per volume, mean words;
and the swapped-minus-matched deltas (BLEU-4 vs region reference and vs full report, clinical macro-F1, CE
macro-F1) with patient-clustered 95% intervals (10,000 resamples).
Input: two generations.json files (dev volumes). Output: <out>/swap_eval.json.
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
from src.common.reports import load_region_combined, load_reports, read_volume_list
from src.common.evaluation.generations import load_generations
from src.common.metrics import radbert_ce, reg2rg_protocol
from src.common.metrics.stats import (bootstrap_macro_delta_clustered, bootstrap_mean_delta_clustered,
                                 macro_micro, patient_groups)

ARMS = ("matched", "swapped")


def _project_labels(texts):
    return np.array([[clinical_f1.label_text(t)[l] for l in clinical_f1.LABELS] for t in texts])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--matched", type=Path, required=True, help="generations.json, dev decode with own evidence")
    ap.add_argument("--swapped", type=Path, required=True, help="generations.json, dev decode with shuffled evidence")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-root", type=Path, default=paths.WORK_ROOT / "cache" / "eval_env")
    ap.add_argument("--ce-threads", type=int, default=min(16, os.cpu_count() or 1))
    args = ap.parse_args()

    volumes = sorted(v.removesuffix(".nii.gz") for v in read_volume_list(paths.SPLITS / "dev_volumes.txt"))
    reports_csv = paths.reports_csv("dev")
    region_ref = load_region_combined(reports_csv, volumes)
    full_ref = load_reports(reports_csv, volumes)
    refs = [region_ref[v] for v in volumes]
    full_refs = [full_ref[v] for v in volumes]
    truth = _project_labels(full_refs)  # clinical truth is always read from the full report
    arms = {"matched": load_generations(args.matched, volumes), "swapped": load_generations(args.swapped, volumes)}
    said = {n: _project_labels(t) for n, t in arms.items()}

    model = radbert_ce.load_model("cpu")
    ce_truth = radbert_ce.official_labels(volumes, "dev")
    ce_said, ce_scores = {}, {}
    for name, texts in arms.items():
        labels, _ = radbert_ce.predict(texts, model, threads=args.ce_threads)
        ce_said[name] = labels.astype(int)
        ce_scores[name] = radbert_ce.f1_scores(ce_truth, labels)

    cache = args.cache_root / f"swap_eval_{int(time.time())}_{os.getpid()}"
    jobs = [{"name": n, "hyps": t, "refs": refs, "cache": str(cache), "bleu4_refs": full_refs} for n, t in arms.items()]
    try:
        with mp.get_context("spawn").Pool(len(jobs)) as pool:
            scored = {n: (s, np.asarray(ps), np.asarray(fs)) for n, s, ps, fs in pool.map(reg2rg_protocol.score_pinned, jobs)}
    finally:
        shutil.rmtree(cache, ignore_errors=True)

    groups = patient_groups(volumes)
    results = {}
    for name, texts in arms.items():
        macro, micro = macro_micro(truth, said[name])
        results[name] = {
            "lexical": {k: float(v) for k, v in scored[name][0].items()},
            "bl4_full_reference": 100 * float(scored[name][2].mean()),
            "clinical_macro_f1": macro, "clinical_micro_f1": micro,
            "distinct_reports": len(set(texts)),
            "positives_per_volume": float(said[name].sum(1).mean()),
            "mean_words": float(np.mean([len(t.split()) for t in texts])),
            "ce_official": {k: v for k, v in ce_scores[name].items() if k != "per_label"},
            "ce_official_per_label_f1": {k: v["f1"] for k, v in ce_scores[name]["per_label"].items()},
        }

    a, b = "swapped", "matched"
    lo, hi = bootstrap_macro_delta_clustered(truth, said[a], said[b], groups)
    bl_lo, bl_hi = bootstrap_mean_delta_clustered(scored[a][1], scored[b][1], groups)
    f_lo, f_hi = bootstrap_mean_delta_clustered(scored[a][2], scored[b][2], groups)
    ce_lo, ce_hi = bootstrap_macro_delta_clustered(ce_truth, ce_said[a], ce_said[b], groups)
    swap_drop = {
        "clinical_macro_f1_delta": results[a]["clinical_macro_f1"] - results[b]["clinical_macro_f1"],
        "clinical_macro_f1_delta_ci95": [lo, hi],
        "bl4_delta": results[a]["lexical"]["BL4"] - results[b]["lexical"]["BL4"],
        "bl4_delta_ci95_x100": [100 * bl_lo, 100 * bl_hi],
        "bl4_full_reference_delta": results[a]["bl4_full_reference"] - results[b]["bl4_full_reference"],
        "bl4_full_reference_delta_ci95_x100": [100 * f_lo, 100 * f_hi],
        "ce_macro_f1_delta": ce_scores[a]["macro_f1"] - ce_scores[b]["macro_f1"],
        "ce_macro_f1_delta_ci95": [ce_lo, ce_hi],
    }
    summary = {"split": "dev", "volumes": len(volumes), "patients": int(groups.max()) + 1,
               "reference": "region_combined", "bootstrap_unit": "patient",
               "arms": results, "swapped_minus_matched": swap_drop}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / paths.result_name("swap_eval.json")).write_text(json.dumps(summary, indent=1) + "\n")
    for name, r in results.items():
        print(f"{name:8s} BL4 {r['lexical']['BL4']:6.2f} clinical-macro {r['clinical_macro_f1']:.4f} "
              f"CE-macro {r['ce_official']['macro_f1']:.4f} distinct {r['distinct_reports']}")
    print("swapped - matched", json.dumps({k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v])
                                           for k, v in swap_drop.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
