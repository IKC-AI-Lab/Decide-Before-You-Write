"""Explain a decoded report set against the evidence it was written from (post-scoring, no model, no network).

    python -m src.gem.run --decode seed42_valid [--generations F] [--records DIR] [--out DIR]

Reads WRITER/decodes/<decode>/generations.json and REFINED/<split>/<evidence_source>.jsonl; writes
EXPLANATIONS/<decode>/<volume>.{json,md} and summary.json. Ground-truth reports and labels are never read.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from src.common import paths
from src.gem import assemble, rag
from src.gem.labels import DEFAULT_MARGIN, LABELS


def run_rag(args, bundles: list[dict], out: Path) -> dict:
    """LLM explanations for every bundle (thread pool, cached in out/llm_cache.jsonl); writes <volume>.rag.md and the rag fields."""
    from concurrent.futures import ThreadPoolExecutor

    llm = rag.LLM(out / "llm_cache.jsonl", args.llm_base_url, args.llm_model, effort=args.reasoning_effort,
                  max_tokens=args.llm_max_tokens)
    sources = assemble.knowledge.load()["sources"]
    started, done = time.time(), [0]

    def one(bundle):
        record = rag.explain_rag(bundle, llm)
        bundle["rag"] = record
        (out / f"{bundle['volume']}.json").write_text(json.dumps(bundle, indent=1) + "\n", encoding="utf-8")
        (out / f"{bundle['volume']}.rag.md").write_text(rag.render_rag_markdown(bundle, record, sources), encoding="utf-8")
        done[0] += 1
        if done[0] % 25 == 0:
            print(f"rag {done[0]}/{len(bundles)} calls={llm.calls} cache_hits={llm.hits} {time.time() - started:.0f}s", flush=True)
        return record

    with ThreadPoolExecutor(max(1, min(args.llm_concurrency, 8))) as pool:
        records = list(pool.map(one, bundles))
    stats = rag.statistics(records, llm)
    return {**stats, "model_requested": llm.model, "model_reported_by_server": llm.server_model, "parameters": llm.params(),
            "prompt_template_sha256_16": rag.PROMPT_HASH, "concurrency": min(args.llm_concurrency, 8),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started)), "seconds": round(time.time() - started, 1)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--decode", default="seed42_valid", help="decode name under WRITER/decodes")
    parser.add_argument("--generations", type=Path, help="default WRITER/decodes/<decode>/generations.json")
    parser.add_argument("--records", type=Path, help="evidence records dir (+ manifest.json); default CT_REFINED/<split>, the CT-only evidence")
    parser.add_argument("--out", type=Path, help="default EXPLANATIONS/<decode>")
    parser.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    parser.add_argument("--rag", action="store_true", help="add LLM expert explanations (needs CTERG_LLM_BASE_URL, CTERG_LLM_API_KEY)")
    parser.add_argument("--llm-base-url", help="default env CTERG_LLM_BASE_URL (OpenAI-compatible, ends in /v1)")
    parser.add_argument("--llm-model", help="default env CTERG_LLM_MODEL")
    parser.add_argument("--llm-concurrency", type=int, default=8)
    parser.add_argument("--reasoning-effort", help="LLM thinking level, default env CTERG_LLM_REASONING_EFFORT or low; "
                        "values are the server's (Qwen server: none, low, medium, xhigh; Claude: low, medium, high, xhigh, max)")
    parser.add_argument("--llm-max-tokens", type=int, help="reply token limit incl. thinking, default env CTERG_LLM_MAX_TOKENS or 4096")
    parser.add_argument("--only", help="comma-separated volumes to explain")
    parser.add_argument("--limit", type=int, help="explain only the first N volumes")
    args = parser.parse_args()

    started = time.time()
    generations = args.generations or paths.WRITER / "decodes" / args.decode / "generations.json"
    payload = json.loads(generations.read_text(encoding="utf-8"))
    records = args.records or paths.CT_REFINED / payload["split"]
    manifest = json.loads((records / "manifest.json").read_text(encoding="utf-8"))
    out = args.out or paths.EXPLANATIONS / args.decode
    out.mkdir(parents=True, exist_ok=True)

    bundles, labels, per_finding, positive = [], Counter(), {}, Counter()
    sentences = unmentioned = missing = explained = 0
    chosen = [g for g in payload["generations"] if not args.only or g["volume"] in args.only.split(",")]
    for item in chosen[: args.limit]:
        source = item.get("evidence_source") or item["volume"]
        if not (records / f"{source}.jsonl").is_file():
            missing += 1
            continue
        bundle = assemble.explain_volume(item["volume"], source, item["generated"],
                                         assemble.read_records(records, source), manifest, args.margin)
        (out / f"{item['volume']}.json").write_text(json.dumps(bundle, indent=1) + "\n", encoding="utf-8")
        (out / f"{item['volume']}.md").write_text(assemble.render_markdown(bundle), encoding="utf-8")
        bundles.append(bundle)
        explained += 1
        sentences += len(bundle["sentences"])
        unmentioned += len(bundle["evidence_present_not_mentioned"])
        labels.update(bundle["label_counts"])
        for sentence in bundle["sentences"]:
            for claim in sentence["claims"]:
                per_finding.setdefault(claim["finding"], Counter())[claim["label"]] += 1
                if claim["polarity"] == "present":
                    positive[claim["evidence_state"]] += 1
    mentions = sum(positive.values())
    summary = {
        "decode": args.decode, "split": payload["split"], "records": str(records.name), "margin": args.margin,
        "volumes_explained": explained, "volumes_without_evidence": missing, "sentences": sentences,
        "label_counts": {label: labels.get(label, 0) for label in LABELS},
        "label_counts_per_finding": {f: {l: c.get(l, 0) for l in LABELS[:-1]} for f, c in sorted(per_finding.items())},
        "positive_mentions_by_evidence_state": dict(sorted(positive.items())),
        "positive_mentions_with_evidence_present": round(positive["present"] / mentions, 4) if mentions else None,
        "evidence_present_not_mentioned": unmentioned,
        "seconds": round(time.time() - started, 1),
    }
    if args.rag:
        summary["rag"] = run_rag(args, bundles, out)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("volumes_explained", "sentences", "label_counts",
                                              "positive_mentions_by_evidence_state", "positive_mentions_with_evidence_present",
                                              "evidence_present_not_mentioned", "seconds")}, indent=1))
    if args.rag:
        print(json.dumps(summary["rag"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
