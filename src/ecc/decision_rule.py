"""Three-way decision rule of the final system, with thresholds per finding chosen on the development split.

For each volume and global finding k, with p the calibrated probability of the CT-only decision record (CT_EVIDENCE):
  present  if the decision is present and p >= pi_hi_k
  absent   if the decision is absent  and p <= pi_lo
  unknown  otherwise.
A finding decided unknown is set to state `unknown` in copies of both the refined and the decision roots; region
records and everything else are copied unchanged. ECC never states an unknown finding (src.ecc.override drops draft
sentences that mention it, src.ecc.consensus silences it after the completion and never adds a neighbour sentence that
mentions it).

Thresholds (`fit`): pi_hi_k in {0.30, 0.35, ..., 0.70}, pi_lo in {0.05, 0.10, 0.15, 0.20}. A finding with at least
MIN_POSITIVES positive official dev labels has its own pi_hi_k; the other findings share one pi_hi; pi_lo is one value.
On the two-state pre-edit report of the development split (override filter + completion with CT_REFINED, writer seed 42)
an unknown finding removes its ECC-stated finding and its RadBERT label; the thresholds maximise the macro CE_lab
(RadBERT labels against the official labels) subject to false stated findings per report <= MARGIN x 0.60 x those of
the two-state report (exact search over pi_lo and the shared pi_hi, a Lagrangian over the own pi_hi_k).

    python -m src.ecc.decision_rule table --decode two_state_override_seed42_dev --out T.npz [--device cuda]
    python -m src.ecc.decision_rule fit --table T.npz --out <RULE>/thresholds.json
    python -m src.ecc.decision_rule apply --refined CT_REFINED --decisions CT_EVIDENCE --thresholds <RULE>/thresholds.json \
        --splits dev valid --out <RULE>        # -> <RULE>/{refined,decisions}/<split>/, <RULE>/rule_stats.json
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from src.common import paths

HI = np.array([0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70])
LO = np.array([0.05, 0.10, 0.15, 0.20])
MIN_POSITIVES = 80
MARGIN = 0.95
FS_RATIO = 0.60


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def decide(state: str, p: float, pi_hi: float, pi_lo: float) -> str:
    if state == "present" and p >= pi_hi:
        return "present"
    if state == "absent" and p <= pi_lo:
        return "absent"
    return "unknown"


def unknown_of(decision_rows: list[dict], thresholds: dict) -> set:
    """Global findings decided unknown for one volume (its CT_EVIDENCE records)."""
    out = set()
    for r in decision_rows:
        if r.get("anatomy") is None:
            t = thresholds[r["finding"]]
            if decide(r["state"], float(r["calibrated_probability"]), t["pi_hi"], t["pi_lo"]) == "unknown":
                out.add(r["finding"])
    return out


def mark_unknown(rows: list[dict], unknown: set) -> list[dict]:
    for r in rows:
        if r.get("anatomy") is None and r["finding"] in unknown:
            r["state"] = "unknown"
    return rows


# ---- apply ---------------------------------------------------------------------------------------------------------

def apply_split(refined: Path, decisions: Path, out: Path, split: str, thresholds: dict) -> dict:
    for kind, src in (("refined", refined), ("decisions", decisions)):
        (out / kind / split).mkdir(parents=True)
        for f in (src / split).iterdir():
            if f.suffix != ".jsonl":
                shutil.copy(f, out / kind / split / f.name)
    c, per_unknown, per_total = Counter(), Counter(), Counter()
    for f in sorted((decisions / split).glob("*.jsonl")):
        dec, ref = read(f), read(refined / split / f.name)
        for r in dec:
            if r.get("anatomy") is not None:
                continue
            t = thresholds[r["finding"]]
            d = decide(r["state"], float(r["calibrated_probability"]), t["pi_hi"], t["pi_lo"])
            c["global_records"] += 1
            per_total[r["finding"]] += 1
            c[f"{r['state']}_to_{d}"] += 1
            per_unknown[r["finding"]] += d == "unknown"
        unknown = unknown_of(dec, thresholds)
        write(out / "decisions" / split / f.name, mark_unknown(dec, unknown))
        write(out / "refined" / split / f.name, mark_unknown(ref, unknown))
        c["volumes"] += 1
    return {"volumes": c.pop("volumes"), "global_records": c["global_records"],
            "present_to_unknown": c["present_to_unknown"], "absent_to_unknown": c["absent_to_unknown"],
            "transitions": dict(c), "unknown_share": sum(per_unknown.values()) / max(c["global_records"], 1),
            "unknown_share_per_finding": {k: per_unknown[k] / per_total[k] for k in sorted(per_total)}}


def apply(refined: Path, decisions: Path, thresholds_file: Path, splits: list[str], out: Path) -> dict:
    thresholds = json.loads(thresholds_file.read_text())["thresholds"]
    for split in splits:
        for kind in ("refined", "decisions"):
            if (out / kind / split).exists():
                raise SystemExit(f"{out / kind / split} exists, not overwritten")
    stats_file = out / "rule_stats.json"
    stats = json.loads(stats_file.read_text()) if stats_file.is_file() else {}
    stats.update(thresholds=str(thresholds_file), refined=str(refined), decisions=str(decisions))
    for split in splits:
        stats[split] = apply_split(refined, decisions, out, split, thresholds)
    out.mkdir(parents=True, exist_ok=True)
    stats_file.write_text(json.dumps(stats, indent=1) + "\n")
    return stats


# ---- dev table and fit ---------------------------------------------------------------------------------------------

def table(decode: str, out: Path, decisions: Path | None = None, split: str = "dev", device: str = "cpu") -> None:
    """Per (volume, finding) of a decode: decision state and calibrated probability, official label, ECC-stated finding,
    RadBERT label."""
    from src.common import clinical_f1
    from src.common.clinical_f1 import LABELS
    from src.common.evaluation.generations import load_generations
    from src.common.metrics import radbert_ce
    root = (decisions or paths.CT_EVIDENCE) / split
    source = paths.WRITER / "decodes" / decode / "generations.json"
    rows = json.loads(source.read_text())
    rows = rows["generations"] if isinstance(rows, dict) else rows
    vols = sorted(r.get("volume") or r.get("evidence_source") for r in rows)
    texts = load_generations(source, vols)
    y = radbert_ce.official_labels(vols, split).astype(int)
    n, k = len(vols), len(LABELS)
    state, p = np.zeros((n, k), "U8"), np.full((n, k), np.nan)
    for i, v in enumerate(vols):
        for r in read(root / f"{radbert_ce.normalise_volume(v)}.jsonl"):
            if r.get("anatomy") is None and r["finding"] in LABELS:
                j = LABELS.index(r["finding"])
                state[i, j], p[i, j] = r["state"], r["calibrated_probability"]
    stated = np.array([[clinical_f1.label_text(t).get(f) == 1 for f in LABELS] for t in texts])
    said, _ = radbert_ce.predict(texts, radbert_ce.load_model(device))
    np.savez(out, vols=np.array(vols), Y=y, st_e=state, p=p, S=stated, L=said.astype(bool), labels=np.array(LABELS))


def _f1(tp, fp, fn):
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)


def _tables(t: dict):
    """False stated findings and RadBERT tp / fp / fn per finding for every (pi_hi, pi_lo) of the grid."""
    S, L, Y, st, p = t["S"], t["L"], t["Y"], t["st_e"], t["p"]
    shape = (Y.shape[1], len(HI), len(LO))
    fs, tp, fp, fn = (np.zeros(shape) for _ in range(4))
    for a, h in enumerate(HI):
        keep = (st == "present") & (p >= h)
        for b, lo in enumerate(LO):
            unknown = ~(keep | ((st == "absent") & (p <= lo)))
            s2, l2 = S & ~unknown, L & ~unknown
            fs[:, a, b] = (s2 & (Y == 0)).sum(0)
            tp[:, a, b], fp[:, a, b], fn[:, a, b] = (l2 & (Y == 1)).sum(0), (l2 & (Y == 0)).sum(0), (~l2 & (Y == 1)).sum(0)
    return fs, _f1(tp, fp, fn)


def fit(table_file: Path, min_positives: int = MIN_POSITIVES, margin: float = MARGIN) -> dict:
    t = dict(np.load(table_file))
    n, labels = len(t["Y"]), [str(x) for x in t["labels"]]
    ref_fs = float((t["S"] & (t["Y"] == 0)).sum(1).mean())
    budget = FS_RATIO * ref_fs * margin
    fs, F = _tables(t)
    K = F.shape[0]
    pos = t["Y"].sum(0)
    own = pos >= min_positives
    best = None
    for b in range(len(LO)):
        for g in range(len(HI)):
            base_fs, base_f = fs[~own, g, b].sum() / n, F[~own, g, b].sum()
            if base_fs > budget:
                continue
            for lam in np.r_[0, np.geomspace(1e-5, 10, 200)]:
                ch = {k: int(np.argmax(F[k, :, b] / K - lam * fs[k, :, b] / n)) for k in np.where(own)[0]}
                total_fs = base_fs + sum(fs[k, a, b] for k, a in ch.items()) / n
                if total_fs > budget:
                    continue
                ce = (base_f + sum(F[k, a, b] for k, a in ch.items())) / K
                if best is None or ce > best[0] + 1e-12:
                    best = (ce, total_fs, [(ch.get(k, g), b) for k in range(K)])
                break   # the smallest lambda within the budget is the best for this (shared pi_hi, pi_lo)
    if best is None:
        raise SystemExit("no thresholds within the false-stated budget")
    ce, total_fs, choice = best
    return {"min_positives": min_positives, "margin": margin, "fs_target": budget,
            "dev": {"fs": total_fs, "ce_lab": ce, "ref_fs": ref_fs, "ref_ce_lab": float(_f1(
                (t["L"] & (t["Y"] == 1)).sum(0), (t["L"] & (t["Y"] == 0)).sum(0), (~t["L"] & (t["Y"] == 1)).sum(0)).mean())},
            "thresholds": {labels[k]: {"pi_hi": round(float(HI[a]), 2), "pi_lo": round(float(LO[c]), 2), "own_hi": bool(own[k]),
                                       "dev_positives": int(pos[k])} for k, (a, c) in enumerate(choice)}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--decode", required=True)
    t.add_argument("--decisions", type=Path, default=None, help="decision root with <split>/ (default: CT_EVIDENCE)")
    t.add_argument("--split", default="dev")
    t.add_argument("--device", default="cpu")
    t.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("fit")
    f.add_argument("--table", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    a_ = sub.add_parser("apply")
    a_.add_argument("--refined", type=Path, required=True)
    a_.add_argument("--decisions", type=Path, required=True)
    a_.add_argument("--thresholds", type=Path, required=True)
    a_.add_argument("--splits", nargs="+", default=["dev", "valid"])
    a_.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "table":
        table(a.decode, a.out, a.decisions, a.split, a.device)
        print(a.out)
    elif a.cmd == "fit":
        res = fit(a.table)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"dataset": paths.DATASET, **res}, indent=1) + "\n")
        print(json.dumps(res["dev"]))
    else:
        stats = apply(a.refined, a.decisions, a.thresholds, a.splits, a.out)
        print(json.dumps({s: {x: stats[s][x] for x in ("present_to_unknown", "absent_to_unknown", "unknown_share")}
                          for s in a.splits}))


if __name__ == "__main__":
    main()
