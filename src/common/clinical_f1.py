#!/usr/bin/env python3
"""F1-A3: clinical F1 against CT-RATE's 18 abnormality labels.

Why this exists
---------------
F1-A2 measured that BLEU-1 is nearly saturated by an image-blind constant string.
A lexical score therefore cannot answer "does this report say the clinically right
things". This module scores the *content* instead: a text -> 18-label extractor is
run over generated reports and compared against CT-RATE's per-volume labels.

Three rows, exactly parallel to the F1-A2 lexical baselines:

  ceiling  -- the extractor run on the REFERENCE reports. This is the highest score
              the extractor can possibly award, and it bounds everything below it.
              If it is low, the extractor (or the GT) is broken, not the model.
  trivial  -- predict every label positive for every case. A model that does not
              beat this has not learned anything label-shaped.
  model    -- the extractor run on generated reports.

Negation
--------
Negation in this corpus is predominantly POSTPOSED ("... was not observed",
"... was not detected" -- 2,100+ reference sentences). A standard NegEx-style
pre-cue detector misses those almost entirely, which is exactly how the upstream
EDM labels ended up with 91.3% of `heart::pericardial_effusion` positives drawn
from sentences that explicitly deny the finding. Both directions are handled here.

Usage:
  python scripts/clinical_f1.py \
      --samples <samples_all.txt> --order-csv <validation_region_report.csv> \
      --labels <valid_predicted_labels.csv> --out clinical.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

# --------------------------------------------------------------------------- #
# 18 CT-RATE abnormalities -> surface forms actually attested in this corpus.
# Frequencies were measured over the 1,564 reference reports before fixing these;
# a pattern that never fires is worse than useless because it silently pins a
# label to 0 for every case.
# --------------------------------------------------------------------------- #
TERMS: dict[str, list[str]] = {
    "Medical material": [r"stent", r"catheter", r"pacemaker", r"suture", r"\bport\b",
                         r"prosthe", r"surgical (material|clip)", r"foreign material",
                         r"drainage tube", r"nasogastric"],
    "Arterial wall calcification": [r"atherosclero", r"calcific plaque",
                                    r"aort\w*[^.]{0,40}calcif", r"calcif\w*[^.]{0,40}aort",
                                    r"arterial wall calcif"],
    # "an increase in the cardiothoracic ratio in favor of the heart" puts the cue
    # BEFORE the term, so the qualifier has to be matched in both directions.
    "Cardiomegaly": [r"cardiomegal", r"heart\w*[^.]{0,30}enlarg", r"enlarg\w*[^.]{0,30}heart",
                     r"cardiothoracic (?:ratio|index)[^.]{0,40}(?:increas|elevat|enlarg)",
                     r"(?:increas|elevat|enlarg)\w*[^.]{0,40}cardiothoracic"],
    "Pericardial effusion": [r"pericardial effusion", r"pericardial thickening-effusion",
                             r"pericardial effusion-thickening", r"effusion[^.]{0,20}pericard"],
    "Coronary artery wall calcification": [r"coronary\w*[^.]{0,40}calcif",
                                           r"calcif\w*[^.]{0,40}coronary", r"coronary artery"],
    "Hiatal hernia": [r"hiatal hernia", r"hiatus hernia"],
    # CT-RATE marks any *affirmed, sized* lymph-node mention positive -- "there are
    # lymph nodes in the mediastinum, the largest reaching 10 mm" counts. Requiring an
    # explicit enlargement qualifier scored a 0.211 ceiling; a bare mention (with the
    # negation logic doing the "no pathologically enlarged ..." work) is the right rule.
    "Lymphadenopathy": [r"lymphadenopath", r"lymphadenomegal", r"lymph node"],
    "Emphysema": [r"emphysema", r"emphysematous"],
    "Atelectasis": [r"atelecta", r"atelectatic"],
    "Lung nodule": [r"nodule", r"nodular (lesion|densit|opacit|formation)"],
    "Lung opacity": [r"opacit", r"ground[- ]glass", r"infiltrat"],
    "Pulmonary fibrotic sequela": [r"fibrotic", r"fibrosis", r"sequela", r"fibroatelecta"],
    "Pleural effusion": [r"pleural effusion", r"pleural thickening-effusion",
                         r"pleural effusion-thickening", r"effusion[^.]{0,20}pleura"],
    "Mosaic attenuation pattern": [r"mosaic"],
    "Peribronchial thickening": [r"peribronchial"],
    "Consolidation": [r"consolidat"],
    "Bronchiectasis": [r"bronchiecta"],
    "Interlobular septal thickening": [r"interlobular", r"septal thickening"],
}

LABELS = list(TERMS)
_COMPILED = {lab: [re.compile(p) for p in pats] for lab, pats in TERMS.items()}

# Postposed cues dominate this corpus; preposed ones are the minority but real.
_NEG_POST = re.compile(
    r"\b(?:was|were|is|are|could)\s+not\s+"
    r"(?:be\s+)?(?:observed|detected|seen|identified|noted|present|evaluated|visualized)"
    r"|\bnot\s+(?:observed|detected|seen|identified|noted|present)\b"
)
_NEG_PRE = re.compile(r"(?:^|[\s,;(])no\b(?!\w)|(?:^|[\s,;(])without\b|\babsence of\b|\bfree of\b")
_NORMAL = re.compile(
    r"\b(?:normal|natural|unremarkable|patent|preserved|within normal limits)\b"
)

_CLAUSE_SPLIT = re.compile(r";|\bbut\b|\bhowever\b|\bwhereas\b")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def label_text(text: str) -> dict[str, int]:
    """Extract the 18 binary labels from one report."""
    out = {lab: 0 for lab in LABELS}
    low = (text or "").lower()
    for sent in _SENT_SPLIT.split(low):
        for clause in _CLAUSE_SPLIT.split(sent):
            clause = clause.strip()
            if not clause:
                continue
            negated = bool(_NEG_POST.search(clause) or _NEG_PRE.search(clause))
            # A bare normality statement ("... are normal.") denies findings only when
            # nothing is positively asserted alongside it; treat it as a negation cue.
            normal_only = bool(_NORMAL.search(clause)) and not negated
            for lab, pats in _COMPILED.items():
                if out[lab]:
                    continue
                if any(p.search(clause) for p in pats) and not negated and not normal_only:
                    out[lab] = 1
    return out


# --------------------------------------------------------------------------- #
def micro_macro(y_true, y_pred):
    """Micro and macro F1 plus per-label detail. Pure python; arrays are tiny."""
    n_lab = len(LABELS)
    tp = [0] * n_lab
    fp = [0] * n_lab
    fn = [0] * n_lab
    for t, p in zip(y_true, y_pred):
        for i in range(n_lab):
            if p[i] and t[i]:
                tp[i] += 1
            elif p[i] and not t[i]:
                fp[i] += 1
            elif not p[i] and t[i]:
                fn[i] += 1

    def f1(a, b, c):
        return 0.0 if 2 * a + b + c == 0 else 2 * a / (2 * a + b + c)

    per = {
        LABELS[i]: {
            "f1": f1(tp[i], fp[i], fn[i]),
            "precision": 0.0 if tp[i] + fp[i] == 0 else tp[i] / (tp[i] + fp[i]),
            "recall": 0.0 if tp[i] + fn[i] == 0 else tp[i] / (tp[i] + fn[i]),
            "support": tp[i] + fn[i],
        }
        for i in range(n_lab)
    }
    return {
        "micro_f1": f1(sum(tp), sum(fp), sum(fn)),
        "macro_f1": sum(v["f1"] for v in per.values()) / n_lab,
        "per_label": per,
    }


def parse_samples(path: str) -> tuple[list[str], list[str]]:
    preds, refs = [], []
    for line in open(path, encoding="utf-8"):
        if line.startswith("PRED:"):
            preds.append(line[5:].strip())
        elif line.startswith("REF :"):
            refs.append(line[5:].strip())
    return preds, refs


def main() -> int:
    ap = argparse.ArgumentParser(description="F1-A3 clinical F1 vs CT-RATE 18 labels")
    ap.add_argument("--samples", required=True)
    ap.add_argument("--order-csv", required=True,
                    help="*_region_report.csv giving the VolumeName order of samples_all.txt")
    ap.add_argument("--labels", required=True, help="*_predicted_labels.csv")
    ap.add_argument("--baseline-json", default=None,
                    help="F1-A2 output (A2_rows_*.json); adds the image-blind constant "
                         "string as a clinical row so the lexical and clinical baselines "
                         "sit in one table")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import pandas as pd

    preds, refs = parse_samples(args.samples)

    order = pd.read_csv(args.order_csv)
    if "Anatomy" in order.columns:
        a = order["Anatomy"]
        order = order[a.isna() | (a.astype(str).str.strip() == "")]
    volumes = [str(v).strip() for v in order["Volumename"]]
    if len(volumes) != len(refs):
        raise SystemExit(f"order mismatch: {len(volumes)} volumes vs {len(refs)} refs")

    gt = pd.read_csv(args.labels).set_index("VolumeName")
    missing = [v for v in volumes if v not in gt.index]
    if missing:
        print(f"[WARN] {len(missing)} volume not in the label file, dropped "
              f"(e.g. {missing[:2]})")
    keep = [i for i, v in enumerate(volumes) if v in gt.index]
    y_true = [[int(gt.loc[volumes[i], lab]) for lab in LABELS] for i in keep]

    rows = {
        "ceiling_reference": [label_text(refs[i]) for i in keep],
        "model_generated": [label_text(preds[i]) for i in keep],
        "trivial_all_positive": [{lab: 1 for lab in LABELS} for _ in keep],
        "trivial_all_negative": [{lab: 0 for lab in LABELS} for _ in keep],
    }

    if args.baseline_json:
        payload = json.loads(Path(args.baseline_json).read_text(encoding="utf-8"))
        const_text = payload.get("constant", {}).get("report")
        if const_text:
            # one fixed, image-blind report emitted for every case
            rows["constant_string"] = [label_text(const_text) for _ in keep]

    results = {}
    for name, dicts in rows.items():
        y_pred = [[d[lab] for lab in LABELS] for d in dicts]
        results[name] = micro_macro(y_true, y_pred)
        results[name]["n"] = len(y_pred)
        results[name]["mean_positive_per_case"] = sum(sum(r) for r in y_pred) / max(len(y_pred), 1)

    results["_gt"] = {
        "n": len(y_true),
        "mean_positive_per_case": sum(sum(r) for r in y_true) / max(len(y_true), 1),
        "prevalence": {LABELS[i]: sum(r[i] for r in y_true) / len(y_true) for i in range(len(LABELS))},
    }

    print(f"\nn={len(y_true)}  GT pozitif/vaka={results['_gt']['mean_positive_per_case']:.2f}\n")
    print(f"  {'satir':<24}{'micro-F1':>10}{'macro-F1':>10}{'poz/vaka':>10}")
    for name in ("ceiling_reference", "model_generated", "constant_string",
                 "trivial_all_positive", "trivial_all_negative"):
        if name not in results:
            continue
        r = results[name]
        print(f"  {name:<24}{r['micro_f1']:10.4f}{r['macro_f1']:10.4f}"
              f"{r['mean_positive_per_case']:10.2f}")

    print(f"\n  {'etiket':<38}{'tavan':>8}{'model':>8}{'GT prev':>9}")
    for lab in LABELS:
        print(f"  {lab:<38}"
              f"{results['ceiling_reference']['per_label'][lab]['f1']:8.3f}"
              f"{results['model_generated']['per_label'][lab]['f1']:8.3f}"
              f"{results['_gt']['prevalence'][lab]:9.3f}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
