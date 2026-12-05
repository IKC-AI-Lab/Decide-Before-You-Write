"""One volume: report + evidence records -> explanation bundle (dict) and expert-readable Markdown."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from src.common.clinical_f1 import LABELS as FINDINGS
from src.gem import kb as knowledge
from src.gem.claims import extract_claims
from src.gem.labels import DEFAULT_MARGIN, LABELS, decision_threshold, label_claim

NOTE = ("GEM is an optional explanation layer applied after scoring. Its labels describe agreement between "
        "report sentences and the model's own evidence, not clinical correctness.")


def read_records(root: Path, volume: str) -> list[dict]:
    text = (Path(root) / f"{volume}.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def index_records(records: list[dict]) -> tuple[dict, dict]:
    """({finding: global record}, {(anatomy, finding): region record})."""
    glob, region = {}, {}
    for r in records:
        if r.get("anatomy") is None:
            glob[r["finding"]] = r
        else:
            region[(r["anatomy"], r["finding"])] = r
    return glob, region


def _evidence(record: dict | None, threshold: float | None) -> dict:
    return {"state": (record or {}).get("state", "missing"), "calibrated_probability": (record or {}).get("calibrated_probability"),
            "threshold": threshold}


def explain_volume(volume: str, evidence_source: str, text: str, records: list[dict], manifest: dict,
                   margin: float = DEFAULT_MARGIN, kb: dict | None = None, kb_limit: int = 3) -> dict:
    glob, region = index_records(records)
    sentences, mentioned, used_sources = [], set(), set()
    for sentence in extract_claims(text):
        claims = []
        for claim in sentence["findings"]:
            finding = claim["finding"]
            mentioned.add(finding)
            record = glob.get(finding)
            result = label_claim(claim["polarity"], record, decision_threshold(manifest, finding), margin)
            entry = {"finding": finding, "polarity": claim["polarity"], **result, "region": None, "knowledge": []}
            for anatomy in claim["regions"]:
                if (anatomy, finding) in region:
                    rec = region[(anatomy, finding)]
                    thr = decision_threshold(manifest, finding, anatomy)
                    entry["region"] = {"anatomy": anatomy, **_evidence(rec, thr),
                                       "agrees": rec["state"] == claim["polarity"] if rec["state"] in ("present", "absent") else None}
                    break
            if claim["polarity"] == "present" or result["evidence_state"] == "present":
                entry["knowledge"] = knowledge.context(finding, kb_limit, kb)
                used_sources.update(s for k in entry["knowledge"] for s in k["sources"])
            claims.append(entry)
        sentences.append({"index": sentence["index"], "text": sentence["text"], "in_impression": sentence["in_impression"],
                          "label": None if claims else "contextual", "kind": sentence["kind"], "claims": claims})
    unmentioned = [{"finding": f, "calibrated_probability": glob[f].get("calibrated_probability"),
                    "threshold": decision_threshold(manifest, f)}
                   for f in FINDINGS if f in glob and glob[f]["state"] == "present" and f not in mentioned]
    counts = Counter(c["label"] for s in sentences for c in s["claims"])
    counts["contextual"] += sum(1 for s in sentences if s["label"] == "contextual")
    all_sources = (kb or knowledge.load())["sources"]
    return {"volume": volume, "evidence_source": evidence_source, "margin": margin, "note": NOTE,
            "label_counts": {label: counts.get(label, 0) for label in LABELS}, "sentences": sentences,
            "evidence_present_not_mentioned": unmentioned,
            "sources": {sid: all_sources[sid] for sid in sorted(used_sources)}}


KIND_TEXT = {"limitation": "technique or limitation statement", "impression": "impression text",
             "normal_statement": "normality or negation statement", "other": "other text"}


def _claim_line(index: int, claim: dict, margin: float) -> str:
    finding = claim["finding"].lower()
    head = f"Sentence {index} states {finding} is {claim['polarity']}; "
    p, thr, state = claim["calibrated_probability"], claim["threshold"], claim["evidence_state"]
    if claim["label"] == "unsupported":
        body = f"the evidence has no decided state for it ({state}) → unsupported."
    else:
        body = f"EDM decided {state} (p = {p:.3f}, threshold {thr:.3f}) → {claim['label'].replace('_', ' ')}."
        if claim["label"] == "weakly_supported":
            body += f" The probability lies within {margin:g} of the threshold."
        elif claim["label"] == "contradicted":
            body += " The sentence and the evidence disagree."
    line = f"- {head}{body}"
    if claim["region"]:
        r = claim["region"]
        verdict = {True: "agrees", False: "disagrees", None: "undecided"}[r["agrees"]]
        line += f" Region {r['anatomy']}: decided {r['state']}, {verdict}."
    if claim["knowledge"]:
        line += " Related: " + "; ".join(f"{k['text']} [{', '.join(k['sources'])}]" for k in claim["knowledge"]) + "."
    return line


def render_markdown(bundle: dict) -> str:
    swapped = bundle["volume"] != bundle["evidence_source"]
    counts = ", ".join(f"{label.replace('_', ' ')} {n}" for label, n in bundle["label_counts"].items())
    lines = [f"# Explanation of the report for {bundle['volume']}", "",
             f"Evidence records: {bundle['evidence_source']}" + (" (another volume's evidence)" if swapped else "") +
             f". Near-threshold margin: {bundle['margin']:g}.", f"Labels: {counts}.", "", "## Sentences", ""]
    for s in bundle["sentences"]:
        lines.append(f"{s['index']}. \"{s['text']}\"")
        if not s["claims"]:
            lines.append(f"- Sentence {s['index']} names none of the 18 findings ({KIND_TEXT[s['kind']]}) → contextual.")
        lines += [_claim_line(s["index"], c, bundle["margin"]) for c in s["claims"]]
        lines.append("")
    lines.append("## Evidence-present findings not mentioned in the report")
    missing = bundle["evidence_present_not_mentioned"]
    lines.append("")
    lines.append("; ".join(f"{m['finding'].lower()} (p = {m['calibrated_probability']:.3f})" for m in missing) + "." if missing else "None.")
    if bundle["sources"]:
        lines += ["", "## Knowledge sources", ""] + [f"- [{sid}] {cite}" for sid, cite in bundle["sources"].items()]
    return "\n".join(lines + ["", f"_{bundle['note']}_", ""])
