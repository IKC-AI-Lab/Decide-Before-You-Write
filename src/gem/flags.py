"""GEM claim flags as a detector of incorrect claims.

Each finding claim of a report (GEM claim extraction, src.gem.assemble.explain_volume on the CT_REFINED records) is
incorrect when its polarity disagrees with the dataset labels. Two flag rules are scored:
  label  the GEM label is not `supported` (the paper's rule)
  risk   the claim's decision risk exceeds theta: 1 - p for a `present` claim, p for an `absent` claim, with p the refined
         global score (calibrated_probability) of the claimed finding; theta is chosen on dev (`choose`) and fixed for test.

python -m src.gem.flags score  --split S --decode D --out X.json [--records R]           # claims + label-rule metrics + theta curve
python -m src.gem.flags choose --dev X_dev.json --out theta.json            # dev rule: max sensitivity s.t. spec >= 0.90, PPV >= 2 x base rate
python -m src.gem.flags apply  --theta theta.json --scored X_test.json --out Y.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.common import paths
from src.common.clinical_f1 import LABELS
from src.common.evaluation.generations import load_generations
from src.gem import assemble
from src.common.metrics import radbert_ce

THETAS = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]


def detector(err: np.ndarray, flag: np.ndarray) -> dict:
    tp, fp = int((flag & err).sum()), int((flag & ~err).sum())
    fn, tn = int((~flag & err).sum()), int((~flag & ~err).sum())
    base = float(err.mean())
    ppv = tp / max(tp + fp, 1)
    return {"claims": len(err), "flagged": int(flag.sum()), "base_rate": base, "sensitivity": tp / max(tp + fn, 1),
            "specificity": tn / max(tn + fp, 1), "ppv": ppv, "ppv_over_base": ppv / max(base, 1e-9)}


def score(a) -> None:
    root = Path(a.records) / a.split if a.records else paths.CT_REFINED / a.split
    manifest = json.loads((root / "manifest.json").read_text())
    rows = json.loads((Path(a.decode) / "generations.json").read_text())
    vols = sorted(r["volume"] for r in (rows["generations"] if isinstance(rows, dict) else rows))
    texts = load_generations(Path(a.decode) / "generations.json", vols)
    Y = radbert_ce.official_labels(vols, a.split).astype(int)
    claims = []
    for i, (v, t) in enumerate(zip(vols, texts)):
        recs = assemble.read_records(root, v)
        glob = {r["finding"]: r for r in recs if r.get("anatomy") is None}
        for s in assemble.explain_volume(v, v, t, recs, manifest)["sentences"]:
            for c in s["claims"]:
                f = c["finding"]
                if f not in LABELS or f not in glob:
                    continue
                p = float(glob[f]["calibrated_probability"])
                claims.append({"volume": v, "finding": f, "polarity": c["polarity"], "label": c["label"],
                               "risk": 1 - p if c["polarity"] == "present" else p,
                               "incorrect": int((c["polarity"] == "present") != bool(Y[i, LABELS.index(f)]))})
    err = np.array([c["incorrect"] for c in claims], bool)
    risk = np.array([c["risk"] for c in claims])
    out = {"dataset": paths.DATASET, "split": a.split, "decode": str(a.decode),
           "label_rule": detector(err, np.array([c["label"] != "supported" for c in claims])),
           "risk_curve": {str(t): detector(err, risk > t) for t in THETAS}, "claims": claims}
    Path(a.out).write_text(json.dumps(out) + "\n")
    print(json.dumps(out["label_rule"]))


def choose(a) -> None:
    d = json.loads(Path(a.dev).read_text())
    ok = [(m["sensitivity"], float(t)) for t, m in d["risk_curve"].items() if m["specificity"] >= 0.90 and m["ppv_over_base"] >= 2.0]
    theta = max(ok)[1] if ok else None
    Path(a.out).write_text(json.dumps({"theta": theta, "rule": "max dev sensitivity s.t. specificity >= 0.90 and PPV >= 2 x base",
                                       "dev": d["risk_curve"].get(str(theta)) if theta is not None else None}, indent=1) + "\n")
    print("theta", theta)


def apply(a) -> None:
    theta = json.loads(Path(a.theta).read_text())["theta"]
    d = json.loads(Path(a.scored).read_text())
    err = np.array([c["incorrect"] for c in d["claims"]], bool)
    risk = np.array([c["risk"] for c in d["claims"]])
    out = {"theta": theta, "split": d["split"], "label_rule": d["label_rule"],
           "risk_rule": detector(err, risk > theta) if theta is not None else None}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score"); s.add_argument("--split", required=True); s.add_argument("--decode", required=True); s.add_argument("--out", required=True)
    s.add_argument("--records", help="refined records root with <split>/ (default: CT_REFINED)")
    c = sub.add_parser("choose"); c.add_argument("--dev", required=True); c.add_argument("--out", required=True)
    p = sub.add_parser("apply"); p.add_argument("--theta", required=True); p.add_argument("--scored", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"score": score, "choose": choose, "apply": apply}[a.cmd](a)


if __name__ == "__main__":
    main()
