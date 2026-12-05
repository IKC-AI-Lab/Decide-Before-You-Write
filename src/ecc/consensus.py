"""Evidence-locked sentence consensus: minimum-Bayes-risk editing of the written report for BLEU-4.

The written report is edited sentence by sentence towards the K training reports nearest to the volume, which stand
in for the unknown reference (pseudo-references): repeatedly the one sentence addition (from sentences found in at
least MIN_COUNT of those reports) or removal that most raises the mean BLEU-4 against the K reports is applied, until
no edit raises it. Sentences are kept in region order; with reorder the finished report's sentences are then moved
one at a time to any position while the same mean BLEU-4 rises (sentence order sets the 4-grams that cross sentence
boundaries). Evidence locks keep the edit clinically bounded: a sentence
that asserts a finding the evidence does not mark present is never added, one that denies a present finding is never
added, and one that asserts a present finding is never removed (findings as read by `src.common.clinical_f1`).

Neighbour space (fit on the training split only): a ridge map from the volume's image features (mean, max and s.d.
of the 3D encoder tokens) and its evidence vector (`src.ecw.retrieval.evidence_vectors`) to a TF-IDF/SVD embedding of
its training report, and a second ridge map to the report's log length. Among the POOL training reports whose own
embedding is nearest (cosine) to the query's predicted one, the K with the highest cosine - LENGTH_WEIGHT x |log
length - predicted log length| are the pseudo-references (nearest-embedding reports alone are short, typical
reports: 99 tokens against 133 in training, which pulls the edit towards short reports). The query is guided by the
report being edited: the predicted embedding is mixed with the report's own TF-IDF/SVD embedding, (1 - DRAFT_WEIGHT)
x predicted + DRAFT_WEIGHT x written, so the neighbours follow what the writer wrote as well as the image and the
evidence.

    python -m src.ecc.consensus fit                         # neighbour space (train)
    python -m src.ecc.consensus select                      # dev grid over (K, LENGTH_WEIGHT, reorder); writes CONSENSUS_CONFIG
                                                                 #   (resumes from PARTIAL when its inputs are unchanged)
    python -m src.ecc.consensus apply --decode seed42_valid # -> decodes/seed42_valid_mbr

Evidence consistency: with `--decisions`, a sentence that denies a finding the decisions mark present is dropped
before completion, so the report never denies a finding it is locked to state.

Findings whose global record in the decisions root is `unknown` (the decision rule, src.ecc.decision_rule) are never
stated: after the narrative is redone with the decisions, sentences that affirm or deny an unknown finding are dropped,
and the edit never adds a neighbour sentence that affirms or denies an unknown finding.

Ablation switches of `apply` (stage 20): --no-reorder, --length-weight 0, --no-locks (no
evidence lock: any frequent sentence may be added, any sentence removed), --empty-start (edit an empty report instead
of the written one: the consensus of the neighbours alone).

Other decisions (module ablation, stage 20): `fit --train-records R --space S [--no-mined]`
fits a neighbour space on another evidence of train, and `apply --records R --space S [--no-mined]` edits with the
locks and the query of that evidence (`--no-mined`: image features and the 18 probabilities only, for the rows
without EDM, whose decisions come from the encoder head).

Selection rule (fixed before any test run): the highest dev BLEU-4 (mean over the writer seeds) whose dev CE macro-F1
and CE micro-F1 are not below those of the unedited reports by more than CE_MARGIN. The grid uses the query without
the written report; DRAFT_WEIGHT is fixed.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from src.common import paths
from src.common import clinical_f1
from src.common.reports import REGION_ORDER, read_volume_list
from src.common.metrics.fast_bleu import bleu, bleu_counts, ngram_counts, tokens

GRID = [(k, w, o) for k in (20, 30, 40) for w in (0.0, 0.05, 0.1, 0.2, 0.4) for o in (False, True)]   # (K, LENGTH_WEIGHT, reorder)
MIN_COUNT = 2
DIGIT = re.compile(r"\d")
POOL = 400
CE_MARGIN = 0.01
SEEDS = (42, 7, 123)
LABEL_GRID = (0.0, 0.05, 0.1, 0.2, 0.4)   # label_weight candidates of `select-labels` (0 = the edit before it)
EMBED_DIM = 256
DRAFT_WEIGHT = 0.2   # weight of the written report's embedding in the neighbour query (`apply`)
RIDGE_ALPHA = 1000.0
SPACE = paths.WRITER / "consensus_space.npz"
CONFIG = paths.WRITER / "consensus_config.json"
CE_THREADS = int(os.environ.get("CTERG_CE_THREADS", 16))   # CPU threads of the CE labeller in the dev selection
PARTIAL = paths.WRITER / "consensus_select_partial.json"   # finished grid rows of an interrupted `select`
_RANK = {region: i for i, region in enumerate(REGION_ORDER)}


def image_row(a_vis_seq) -> np.ndarray:
    """Mean, max and s.d. of one volume's 3D encoder tokens."""
    import torch
    a = a_vis_seq.float()
    return torch.cat([a.mean(0), a.max(0).values, a.std(0)]).numpy()


def image_features(split: str, volumes: list[str]) -> np.ndarray:
    import torch
    return np.stack([image_row(torch.load(paths.FEATURES / split / f"{v}.nii.gz.pt", map_location="cpu",
                                          weights_only=True)["a_vis_seq"]) for v in volumes])


def default_records(split: str):
    return paths.REFINED / "train" if split == "train" else paths.CT_REFINED / split


def query_features(split: str, volumes: list[str], records=None, mined: bool = True) -> np.ndarray:
    from src.ecw.retrieval import evidence_vectors
    records = records or default_records(split)
    return np.hstack([image_features(split, volumes), evidence_vectors(records, volumes, split, mined)])


def training_reports(records=None) -> tuple[list[str], list[str]]:
    from src.ecw.train import region_combined_targets
    records = records or default_records("train")
    volumes = [v.removesuffix(".nii.gz") for v in read_volume_list(paths.SPLITS / "train_volumes.txt")]
    volumes = [v for v in volumes if (records / f"{v}.jsonl").is_file()]
    targets = region_combined_targets(paths.reports_csv("train"), volumes)
    return volumes, [targets[v] for v in volumes]


def fit(records=None, space=None, mined: bool = True) -> None:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import Ridge
    space = space or SPACE
    volumes, texts = training_reports(records)
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(texts)
    embedding = TruncatedSVD(EMBED_DIM, random_state=0).fit_transform(tfidf.transform(texts))
    x = query_features("train", volumes, records, mined)
    mean, scale = x.mean(0), x.std(0) + 1e-6
    ridge = Ridge(alpha=RIDGE_ALPHA).fit((x - mean) / scale, embedding)
    log_length = np.log([len(tokens(t)) for t in texts])
    length = Ridge(alpha=RIDGE_ALPHA).fit((x - mean) / scale, log_length)
    space.parent.mkdir(parents=True, exist_ok=True)
    np.savez(space, mean=mean, scale=scale, coef=ridge.coef_, intercept=ridge.intercept_,
             length_coef=length.coef_, length_intercept=length.intercept_, log_length=log_length,
             embedding=embedding / np.linalg.norm(embedding, axis=1, keepdims=True), volumes=np.array(volumes),
             texts=np.array(texts), mined=mined)
    print(f"neighbour space: {len(volumes)} training reports, {x.shape[1]} features -> {EMBED_DIM} dims -> {space}")


def neighbours(split: str, volumes: list[str], k: int, length_weight: float, records=None, space=None,
               mined: bool = True, presents=None, label_weight: float = 0.0, drafts=None,
               draft_weight: float = 0.0) -> list[list[str]]:
    return neighbours_of(query_features(split, volumes, records, mined), k, length_weight, space, presents, label_weight,
                         drafts, draft_weight)


_PROJECTION: dict = {}


def text_embedding(texts: list[str], space=None) -> np.ndarray:
    """Unit TF-IDF/SVD embedding of `texts` in a neighbour space's report embedding (the projection of `fit`, refitted
    on the space's training reports with the same parameters and seed)."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    path = Path(space or SPACE)
    key = (str(path), path.stat().st_mtime_ns)
    if key not in _PROJECTION:
        reports = [str(t) for t in np.load(path)["texts"]]
        tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True).fit(reports)
        _PROJECTION[key] = (tfidf, TruncatedSVD(EMBED_DIM, random_state=0).fit(tfidf.transform(reports)))
    tfidf, svd = _PROJECTION[key]
    e = svd.transform(tfidf.transform(texts))
    return e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)


_LABELS: dict = {}


def report_labels(space=None) -> np.ndarray:
    """Present-finding matrix (training reports x clinical_f1.LABELS) of a neighbour space's reports, cached beside it."""
    path = Path(space or SPACE)
    cache = path.with_name(path.stem + "_labels.npy")
    key = (str(path), path.stat().st_mtime_ns)
    if key not in _LABELS:
        if cache.is_file() and cache.stat().st_mtime_ns >= path.stat().st_mtime_ns:
            _LABELS[key] = np.load(cache)
        else:
            texts = np.load(path)["texts"]
            rows = [clinical_f1.label_text(str(t)) for t in texts]
            _LABELS[key] = np.array([[r.get(l, 0) == 1 for l in clinical_f1.LABELS] for r in rows], dtype=bool)
            np.save(cache, _LABELS[key])
    return _LABELS[key]


def label_agreement(labels: np.ndarray, present: set) -> np.ndarray:
    """Jaccard overlap of each report's present findings with the evidence's present findings (1 when both are empty)."""
    want = np.array([l in present for l in clinical_f1.LABELS], dtype=bool)
    inter = (labels & want).sum(1)
    union = (labels | want).sum(1)
    return np.where(union == 0, 1.0, inter / np.maximum(union, 1))


def neighbours_of(query: np.ndarray, k: int, length_weight: float, space=None, presents=None,
                  label_weight: float = 0.0, drafts=None, draft_weight: float = 0.0) -> list[list[str]]:
    """Pseudo-references per row of `query` (image features followed by the evidence vector, as query_features).

    draft_weight > 0 mixes the predicted embedding with the embedding of each row's written report (`drafts`).
    label_weight > 0 adds label_weight x the Jaccard agreement of each candidate report's findings with the
    volume's present findings (`presents`, one set per row) to the ranking score of the POOL candidates."""
    labels = report_labels(space) if label_weight else None
    written = text_embedding(drafts, space) if draft_weight and drafts is not None else None
    space = np.load(space or SPACE)
    x = (query - space["mean"]) / space["scale"]
    predicted = x @ space["coef"].T + space["intercept"]
    predicted /= np.linalg.norm(predicted, axis=1, keepdims=True)
    if written is not None:
        predicted = (1 - draft_weight) * predicted + draft_weight * written
        predicted /= np.linalg.norm(predicted, axis=1, keepdims=True)
    similarity = predicted @ space["embedding"].T
    length = x @ space["length_coef"] + space["length_intercept"]
    texts = space["texts"]
    rows = []
    for i in range(len(query)):
        pool = np.argsort(-similarity[i])[:POOL]
        score = similarity[i, pool] - length_weight * np.abs(space["log_length"][pool] - length[i])
        if label_weight:
            score = score + label_weight * label_agreement(labels[pool], presents[i])
        rows.append([str(texts[j]) for j in pool[np.argsort(-score)[:k]]])
    return rows


def present_findings(split: str, volume: str, records=None) -> set:
    rows = (json.loads(line) for line in open((records or default_records(split)) / f"{volume}.jsonl"))
    return {r["finding"] for r in rows if r["anatomy"] is None and r["state"] == "present"}


def unknown_findings(split: str, volume: str, records=None) -> set:
    rows = (json.loads(line) for line in open((records or default_records(split)) / f"{volume}.jsonl"))
    return {r["finding"] for r in rows if r["anatomy"] is None and r["state"] == "unknown"}


def silence(text: str, unknown: set) -> str:
    """The text without the sentences that affirm or deny a finding in `unknown` (unchanged when none does)."""
    from src.ecc.phrases import sentences
    if not unknown:
        return text
    parts = sentences(text)
    kept = [s for s in parts if not ((_flags(s)[0] | _flags(s)[1]) & unknown)]
    return text if len(kept) == len(parts) else " ".join(kept)


def consistent(narrative: str, row: list) -> str:
    """The narrative without the sentences that deny a finding marked present in `row` (clinical_f1.LABELS order)."""
    from src.ecc.completion import negated_by_narrative
    from src.ecc.phrases import sentences
    present = {clinical_f1.LABELS[i] for i, v in enumerate(row) if v == 1}
    return " ".join(s for s in sentences(narrative) if not (negated_by_narrative(s) & present))


def recomplete(rows: list[dict], decisions) -> list:
    """ECC completion of each decode row's narrative redone with the present findings of `decisions` (records root),
    after the evidence-consistency filter."""
    from src.ecc.completion import complete_report, decision_row
    from src.ecc.phrases import load_bank
    from src.ecw.recase import load_table
    table, bank = load_table(paths.RECASE_TABLE), load_bank(paths.PHRASE_BANK)
    missing = [r["volume"] for r in rows if "narrative" not in r]
    if missing:
        raise SystemExit(f"--decisions needs decodes with completion (no narrative for {missing[:3]})")
    out = []
    for r in rows:
        row = decision_row(decisions, r["evidence_source"])
        out.append(complete_report(consistent(r["narrative"], row), row, table, bank))
    return out


class _Text:
    """Sentence helpers shared by the worker processes."""

    def __init__(self):
        from src.common.data.ctrg import FALLBACK
        from src.ecc.phrases import load_bank
        self.fallback = FALLBACK
        self.regions = load_bank(paths.PHRASE_BANK)["sentence_region"] if paths.PHRASE_BANK.is_file() else {}

    def region(self, sentence: str) -> str:
        from src.ecc.phrases import key
        return self.regions.get(key(sentence)) or next((r for r, words in self.fallback if re.search(words, sentence, re.I)), "lung")

    def ordered(self, sentences: list[str]) -> list[str]:
        return [s for _, s in sorted(((_RANK.get(self.region(s), len(_RANK)), i), s) for i, s in enumerate(sentences))]

    def compose(self, sentences: list[str]) -> str:
        return " ".join(self.ordered(sentences))


_TEXT = None


def _flags(sentence: str) -> tuple[set, set]:
    from src.ecc.completion import negated_by_narrative
    stated = clinical_f1.label_text(sentence)
    return {label for label, value in stated.items() if value == 1}, negated_by_narrative(sentence)


def edit(report: str, pseudo_references: list[str], min_count: int, present: set, reorder: bool = False,
         locks: bool = True, no_numbers: bool = False, unknown: frozenset = frozenset()) -> str:
    """The evidence-locked consensus edit of one report (see the module docstring); locks=False drops the locks;
    no_numbers (the no-numbers rule) never adds a neighbour sentence that contains a digit (measurements, counts)."""
    global _TEXT
    from src.ecc.phrases import key, sentences
    _TEXT = _TEXT or _Text()
    refs = [ngram_counts(tokens(r)) for r in pseudo_references]   # counted once: the same scores, several times faster
    def utility(text: str) -> float:
        hyp = ngram_counts(tokens(text))
        return float(np.mean([bleu_counts(hyp, r) for r in refs]))
    counts, first = collections.Counter(), {}
    for r in pseudo_references:
        for s in {key(x): x for x in sentences(r)}.values():
            counts[key(s)] += 1
            first.setdefault(key(s), s)
    pool = []
    for k, n in counts.items():
        asserted, denied = _flags(first[k])
        if (n >= min_count and (not locks or (not (asserted - present) and not (denied & present)))
                and not ((asserted | denied) & unknown)):
            if not (no_numbers and DIGIT.search(first[k])):
                pool.append(first[k])
    current = list(dict.fromkeys(sentences(report)))
    locked = {key(s) for s in current if _flags(s)[0] & present} if locks else set()
    best = utility(_TEXT.compose(current))
    while True:
        have = {key(s) for s in current}
        moves = ([current + [s] for s in pool if key(s) not in have]
                 + [current[:i] + current[i + 1:] for i in range(len(current)) if key(current[i]) not in locked])
        if not moves:
            break
        scores = [utility(_TEXT.compose(m)) for m in moves]
        j = int(np.argmax(scores))
        if scores[j] <= best + 1e-9:
            break
        best, current = scores[j], moves[j]
    if not reorder:
        return _TEXT.compose(current)
    current = _TEXT.ordered(current)
    while True:
        moves = []
        for i in range(len(current)):
            rest = current[:i] + current[i + 1:]
            moves += [rest[:j] + [current[i]] + rest[j:] for j in range(len(rest) + 1) if j != i]
        if not moves:
            break
        scores = [utility(" ".join(m)) for m in moves]
        j = int(np.argmax(scores))
        if scores[j] <= best + 1e-9:
            break
        best, current = scores[j], moves[j]
    return " ".join(current)


def _edit_job(job):
    return edit(*job)


def edit_all(split: str, volumes: list[str], reports: list[str], k: int, length_weight: float,
             reorder: bool = False, locks: bool = True, records=None, space=None, mined: bool = True,
             label_weight: float = 0.0, decisions=None, no_numbers: bool = False,
             draft_weight: float = 0.0) -> list[str]:
    presents = [present_findings(split, v, decisions or records) for v in volumes]
    unknowns = [frozenset(unknown_findings(split, v, decisions or records)) for v in volumes]
    guided = draft_weight if any(reports) else 0.0
    near = neighbours(split, volumes, k, length_weight, records, space, mined, presents, label_weight, reports, guided)
    jobs = [(reports[i], near[i], MIN_COUNT, presents[i], reorder, locks, no_numbers, unknowns[i]) for i in range(len(volumes))]
    with get_context("fork").Pool(int(os.environ.get("CTERG_EDIT_WORKERS", min(48, os.cpu_count() or 1)))) as pool:
        return pool.map(_edit_job, jobs, chunksize=1)


def apply(decode: str, k: int, length_weight: float, name: str | None = None, reorder: bool = False,
          locks: bool = True, empty_start: bool = False, records=None, space=None, mined: bool = True,
          label_weight: float = 0.0, decisions=None, no_numbers: bool = False,
          draft_weight: float = DRAFT_WEIGHT) -> str:
    source = paths.WRITER / "decodes" / decode / "generations.json"
    payload = json.loads(source.read_text())
    split = payload["split"]
    volumes = [r["volume"].removesuffix(".nii.gz") for r in payload["generations"]]
    rows = payload["generations"]
    if decisions is not None:
        for row, text in zip(rows, recomplete(rows, decisions)):
            unknown = unknown_findings(split, row["evidence_source"], decisions)
            row["completed_before"], row["generated"] = row["generated"], silence(text, unknown)
    start = ["" if empty_start else r["generated"] for r in rows]
    if records is not None and space is None:
        raise SystemExit("--records needs the neighbour space fitted on the same evidence (--space)")
    edited = edit_all(split, volumes, start, k, length_weight, reorder, locks, records, space, mined, label_weight,
                      decisions, no_numbers, draft_weight)
    for row, text in zip(rows, edited):
        row["written"], row["generated"] = row["generated"], text
    name = name or f"{decode}_mbr"
    payload.update(run_id=name, consensus={"k": k, "length_weight": length_weight, "reorder": reorder, "locks": locks,
                                           "empty_start": empty_start, "min_count": MIN_COUNT, "pool": POOL,
                                           "space": str(space or SPACE), "mined": mined,
                                           "label_weight": label_weight, "no_numbers": no_numbers,
                                           "draft_weight": 0.0 if empty_start else draft_weight,
                                           "decisions": str(decisions or records or default_records(split)),
                                           "records": str(records or default_records(split))})
    out = paths.WRITER / "decodes" / name / "generations.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"{name}: {len(edited)} reports (K {k}, length weight {length_weight:g}, reorder {reorder}, locks {locks}, "
          f"empty start {empty_start}, label weight {label_weight:g}, draft weight {draft_weight:g}) -> {out}")
    return name


def select_stamp(written: dict) -> str:
    """Fingerprint of everything a grid row depends on (dev reports, grid, edit constants, neighbour space)."""
    inputs = [[written[s] for s in SEEDS], GRID, MIN_COUNT, POOL, CE_MARGIN, SPACE.stat().st_size, SPACE.stat().st_mtime_ns]
    return hashlib.sha256(json.dumps(inputs).encode()).hexdigest()


def select() -> None:
    from src.common.evaluation.compare_decodes import references
    from src.common.evaluation.generations import load_generations
    from src.common.metrics import radbert_ce
    from src.common.metrics.stats import macro_micro
    volumes, refs = references("dev")
    model = radbert_ce.load_model("cpu")
    ref_labels = radbert_ce.predict(refs, model, threads=CE_THREADS)[0].astype(int)
    def score(texts):
        hyp = radbert_ce.predict(texts, model, threads=CE_THREADS)[0].astype(int)
        macro, micro = macro_micro(ref_labels, hyp)[:2]
        return {"BL4": 100 * float(np.mean([bleu(tokens(h), tokens(r)) for h, r in zip(texts, refs)])),
                "CE_macro": float(macro), "CE_micro": float(micro)}
    written = {s: load_generations(paths.WRITER / "decodes" / f"seed{s}_dev" / "generations.json", volumes) for s in SEEDS}
    mean = lambda rows: {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}
    table = {"written": mean([score(written[s]) for s in SEEDS])}
    print("written", table["written"], flush=True)
    stamp = select_stamp(written)
    saved = json.loads(PARTIAL.read_text()) if PARTIAL.is_file() else {}
    saved = saved.get("candidates", {}) if saved.get("stamp") == stamp else {}
    for k, weight, order in GRID:
        name = f"{k},{weight:g},{order}"
        table[name] = saved.get(name) or dict(mean([score(edit_all("dev", volumes, written[s], k, weight, order))
                                                    for s in SEEDS]), k=k, length_weight=weight, reorder=order)
        print(k, weight, order, table[name], "(resumed)" if name in saved else "", flush=True)
        PARTIAL.write_text(json.dumps({"stamp": stamp, "candidates": {n: c for n, c in table.items() if n != "written"}}))
    base = table["written"]
    allowed = [c for name, c in table.items() if name != "written" and c["CE_macro"] >= base["CE_macro"] - CE_MARGIN
               and c["CE_micro"] >= base["CE_micro"] - CE_MARGIN]
    chosen = max(allowed, key=lambda c: c["BL4"]) if allowed else None
    record = {"k": chosen and chosen["k"], "length_weight": chosen and chosen["length_weight"],
              "reorder": bool(chosen and chosen["reorder"]),
              "rule": f"highest dev BL-4 (mean of seeds {list(SEEDS)}) with dev CE macro and micro >= written - {CE_MARGIN}",
              "candidates": table, "dev_volumes": len(volumes)}
    CONFIG.write_text(json.dumps(record, indent=1) + "\n")
    PARTIAL.unlink(missing_ok=True)
    print(f"chosen: {chosen and (chosen['k'], chosen['length_weight'], chosen['reorder'])} -> {CONFIG}")


def select_labels(decisions=None) -> None:
    """Dev choice of label_weight (LABEL_GRID) at the chosen (K, length weight, reorder), by the rule of `select`."""
    from src.common.evaluation.compare_decodes import references
    from src.common.evaluation.generations import load_generations
    from src.common.metrics import radbert_ce
    from src.common.metrics.stats import macro_micro
    config = json.loads(CONFIG.read_text())
    k, weight, order = config["k"], config["length_weight"], bool(config["reorder"])
    volumes, refs = references("dev")
    model = radbert_ce.load_model("cpu")
    ref_labels = radbert_ce.predict(refs, model, threads=CE_THREADS)[0].astype(int)
    def score(texts):
        hyp = radbert_ce.predict(texts, model, threads=CE_THREADS)[0].astype(int)
        macro, micro = macro_micro(ref_labels, hyp)[:2]
        return {"BL4": 100 * float(np.mean([bleu(tokens(h), tokens(r)) for h, r in zip(texts, refs)])),
                "CE_macro": float(macro), "CE_micro": float(micro)}
    written = {s: load_generations(paths.WRITER / "decodes" / f"seed{s}_dev" / "generations.json", volumes) for s in SEEDS}
    if decisions is not None:   # completion redone with these decisions (the written reports they give)
        for s in SEEDS:
            rows = {r["volume"].removesuffix(".nii.gz"): r for r in json.loads(
                (paths.WRITER / "decodes" / f"seed{s}_dev" / "generations.json").read_text())["generations"]}
            written[s] = recomplete([rows[v] for v in volumes], decisions)
    mean = lambda rows: {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}
    table = {"written": mean([score(written[s]) for s in SEEDS])}
    print("written", table["written"], flush=True)
    for lw in LABEL_GRID:
        table[f"{lw:g}"] = dict(mean([score(edit_all("dev", volumes, written[s], k, weight, order, label_weight=lw,
                                                     decisions=decisions))
                                      for s in SEEDS]), label_weight=lw)
        print("label weight", lw, table[f"{lw:g}"], flush=True)
    base = table["written"]
    allowed = [c for name, c in table.items() if name != "written" and c["CE_macro"] >= base["CE_macro"] - CE_MARGIN
               and c["CE_micro"] >= base["CE_micro"] - CE_MARGIN]
    chosen = max(allowed, key=lambda c: c["BL4"]) if allowed else {"label_weight": 0.0}
    config.update(label_weight=chosen["label_weight"], label_candidates=table,
                  decisions=str(decisions) if decisions else None,
                  label_rule=f"label_weight in {list(LABEL_GRID)} at the chosen K / length weight / reorder: "
                             f"highest dev BL-4 with dev CE macro and micro >= written - {CE_MARGIN}")
    CONFIG.write_text(json.dumps(config, indent=1) + "\n")
    print(f"chosen label weight: {chosen['label_weight']} -> {CONFIG}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    fitting = sub.add_parser("fit")
    sub.add_parser("select")
    labels = sub.add_parser("select-labels")
    labels.add_argument("--decisions", type=Path, default=None, help="ECC decision records of dev (default: the evidence)")
    run = sub.add_parser("apply")
    for p in (fitting, run):
        p.add_argument("--space", type=Path, default=None, help="neighbour space file (default: WRITER/consensus_space.npz)")
        p.add_argument("--no-mined", action="store_true", help="query without the report-mined probabilities")
    fitting.add_argument("--train-records", type=Path, default=None, help="train evidence (default: REFINED/train)")
    run.add_argument("--records", type=Path, default=None, help="decision records of the split (default: CT_REFINED/<split>)")
    run.add_argument("--decode", required=True, help="decode name under <WRITER>/decodes")
    run.add_argument("--k", type=int, default=None, help="default: CONSENSUS_CONFIG")
    run.add_argument("--length-weight", type=float, default=None, help="default: CONSENSUS_CONFIG")
    run.add_argument("--name", default=None, help="default: <decode>_mbr")
    run.add_argument("--decisions", type=Path, default=None,
                     help="ECC decision records of the split: completion is redone from the narrative and the locks read them")
    run.add_argument("--label-weight", type=float, default=None, help="default: CONSENSUS_CONFIG (0 when absent)")
    run.add_argument("--no-reorder", action="store_true", help="ablation: skip the sentence reorder")
    run.add_argument("--no-locks", action="store_true", help="ablation: drop the evidence locks")
    run.add_argument("--empty-start", action="store_true", help="ablation: edit an empty report (neighbours only)")
    run.add_argument("--no-numbers", action="store_true", help="no-numbers rule: no neighbour sentence with a digit")
    run.add_argument("--draft-weight", type=float, default=DRAFT_WEIGHT,
                     help="weight of the written report's embedding in the neighbour query (0: image + evidence only)")
    args = parser.parse_args()
    if args.command == "fit":
        fit(args.train_records, args.space, not args.no_mined)
    elif args.command == "select":
        select()
    elif args.command == "select-labels":
        select_labels(args.decisions)
    else:
        chosen = json.loads(CONFIG.read_text()) if CONFIG.is_file() else {}
        k = args.k or chosen.get("k")
        weight = args.length_weight if args.length_weight is not None else chosen.get("length_weight")
        if not k or weight is None:
            raise SystemExit("no K / length weight: run `select` first or pass --k and --length-weight")
        apply(args.decode, k, weight, args.name, bool(chosen.get("reorder", False)) and not args.no_reorder,
              not args.no_locks, args.empty_start, args.records, args.space, not args.no_mined,
              args.label_weight if args.label_weight is not None else chosen.get("label_weight", 0.0), args.decisions,
              args.no_numbers, args.draft_weight)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
