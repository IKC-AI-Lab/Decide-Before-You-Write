"""Report sentences -> claims over the 18-finding vocabulary.

Uses the extractor of the scorer and the completion step (`clinical_f1` patterns, clause split and
negation/normality cues), so a claim and the evidence record of a finding share one vocabulary.
"""
from __future__ import annotations

import re

from src.common import clinical_f1 as metric

# anatomy of the published region records -> words that mention it
REGION_TERMS = {
    "mediastinal tissue": r"mediastin|paratracheal|prevascular|subcarinal|hilar",
    "lung": r"\blungs?\b|pulmonary|parenchym|\blobes?\b",
    "abdominal tissue": r"abdomin|retroperiton|periportal|celiac",
    "bone": r"\bbon(?:e|es|y)\b|vertebra|osseous|\bribs?\b|sternum|skeletal",
    "clavicle": r"clavic",
}
_REGIONS = {name: re.compile(pattern) for name, pattern in REGION_TERMS.items()}
_LIMITATION = re.compile(r"\b(?:limited|limitation|artifacts?|non-?contrast|without contrast|motion|suboptimal|optimally|cannot be|can not be|"
                         r"not be evaluated|not (?:fully )?evaluated|could not be|not given)\b")
_IMPRESSION = re.compile(r"^\s*impression\s*:", re.I)


def clause_polarity(clause: str) -> str:
    """'absent' when the clause is negated or a bare normality statement, else 'present'."""
    negated = metric._NEG_POST.search(clause) or metric._NEG_PRE.search(clause)
    return "absent" if negated or metric._NORMAL.search(clause) else "present"


def sentence_findings(sentence: str) -> list[dict]:
    """One entry per finding named in the sentence: polarity (present if any clause asserts it) and regions."""
    found: dict[str, dict] = {}
    for clause in metric._CLAUSE_SPLIT.split(sentence.lower()):
        clause = clause.strip()
        if not clause:
            continue
        polarity = clause_polarity(clause)
        regions = [name for name, pattern in _REGIONS.items() if pattern.search(clause)]
        for finding, patterns in metric._COMPILED.items():
            if any(p.search(clause) for p in patterns):
                entry = found.setdefault(finding, {"finding": finding, "polarity": "absent", "regions": []})
                if polarity == "present":
                    entry["polarity"] = "present"
                entry["regions"] += [r for r in regions if r not in entry["regions"]]
    return list(found.values())


def context_kind(sentence: str, in_impression: bool) -> str:
    low = sentence.lower()
    if _LIMITATION.search(low):
        return "limitation"
    if in_impression:
        return "impression"
    return "normal_statement" if metric._NORMAL.search(low) or metric._NEG_PRE.search(low) else "other"


def extract_claims(text: str) -> list[dict]:
    """Sentences in order: {index, text, in_impression, findings (possibly empty), kind (when no finding)}."""
    out, in_impression = [], False
    for index, sentence in enumerate((s for s in metric._SENT_SPLIT.split((text or "").strip()) if s.strip()), 1):
        in_impression = in_impression or bool(_IMPRESSION.match(sentence))
        findings = sentence_findings(sentence)
        out.append({"index": index, "text": sentence.strip(), "in_impression": in_impression, "findings": findings,
                    "kind": None if findings else context_kind(sentence, in_impression)})
    return out
