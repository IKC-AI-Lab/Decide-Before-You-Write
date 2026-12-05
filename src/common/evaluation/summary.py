"""One Markdown table of the stage 17-18 outputs: lexical and CE means per system (cmp_*), GREEN (green/), safety
(safety.json) and the Holm-corrected paired contrasts (holm.json).

python -m src.common.evaluation.summary --root RESULTS/final [--dataset ctrg]   -> RESULTS/final/SUMMARY.md
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

LEXICAL = ("BL4", "MTR", "RGL", "CIDEr")
SAFETY = ("false_stated", "false_denied", "precision", "recall", "micro_f1")


def _mean_sd(pair: list[float], digits: int) -> str:
    mean, sd = pair
    return f"{mean:.{digits}f}" + (f" ± {sd:.{digits}f}" if sd > 1e-9 else "")


def _systems(root: Path) -> dict[str, dict]:
    """cmp_<candidate>_vs_<reference>/compare_valid*.json -> {system: summary (metric -> [mean, sd])}."""
    out: dict[str, dict] = {}
    for d in sorted(root.glob("cmp_*_vs_*")):
        cand, ref = d.name[len("cmp_"):].split("_vs_")
        summary = json.loads(next(d.glob("compare_valid*.json")).read_text())["summary"]
        out.setdefault(cand, summary["candidate"])
        out.setdefault(ref, summary["reference"])
    return out


def _green(root: Path) -> dict[str, float]:
    """green_<system>[_seed<S>].json -> {system: mean GREEN over seeds}."""
    scores: dict[str, list[float]] = {}
    for f in (root / "green").glob("green_*.json"):
        system = f.stem[len("green_"):].split("_seed")[0]
        scores.setdefault(system, []).append(json.loads(f.read_text())["mean_native"])
    return {k: statistics.mean(v) for k, v in scores.items()}


def _safety(root: Path) -> dict[str, dict[str, float]]:
    """safety.json -> {system: metric means over seeds}."""
    path = root / "safety.json"
    if not path.is_file():
        return {}
    rows = json.loads(path.read_text())["systems"]
    grouped: dict[str, list[dict]] = {}
    for name, row in rows.items():
        grouped.setdefault(name.split("_seed")[0], []).append(row)
    return {k: {m: statistics.mean(r[m] for r in v) for m in SAFETY} for k, v in grouped.items()}


def summary(root: Path, dataset: str) -> str:
    systems, green, safety = _systems(root), _green(root), _safety(root)
    lines = [f"# Final test-split results ({dataset})", "",
             "Means over seeds 42 / 7 / 123 where the system has seeds (± SD). Written by "
             "`python -m src.common.evaluation.summary` from `cmp_*/`, `green/`, `safety.json` and `holm.json`.", "",
             "| system | BL4 | MTR | RGL | CIDEr | CE macro F1 (official) | GREEN | false stated | false denied "
             "| label P | label R | label F1 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in sorted(systems, key=lambda n: (n not in ("final", "gated"), n)):
        m = systems[name]
        cells = [_mean_sd(m[k], 2) for k in LEXICAL] + [_mean_sd(m["CE_off_macro"], 4)]
        cells.append(f"{green[name]:.4f}" if name in green else "–")
        cells += [f"{safety[name][k]:.3f}" for k in SAFETY] if name in safety else ["–"] * len(SAFETY)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    holm_path = root / "holm.json"
    if holm_path.is_file():
        h = json.loads(holm_path.read_text())
        lines += ["", f"Paired contrasts (two-level bootstrap over patients × seeds, {h['n_boot']} resamples, seed "
                      f"{h['seed']}; Holm over the family):", "",
                  "| contrast (a − b) | a | b | Δ | 95% CI | p | p (Holm) | reject |",
                  "|---|---|---|---|---|---|---|---|"]
        for key in h["family"]:
            t, r = h["tests"][key], h["holm"][key]
            lo, hi = t["ci95"]
            lines.append(f"| {key} | {t['a']:.4f} | {t['b']:.4f} | {t['delta']:+.4f} | [{lo:+.4f}, {hi:+.4f}] "
                         f"| {t['p']:.4f} | {r['p_holm']:.4f} | {'yes' if r['reject'] else 'no'} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, required=True, help="RESULTS/final of stages 17-18")
    ap.add_argument("--dataset", default=None, help="title only; default: the dataset in holm.json")
    a = ap.parse_args()
    dataset = a.dataset or json.loads((a.root / "holm.json").read_text()).get("dataset", "")
    (a.root / "SUMMARY.md").write_text(summary(a.root, dataset))
    print(a.root / "SUMMARY.md")


if __name__ == "__main__":
    main()
