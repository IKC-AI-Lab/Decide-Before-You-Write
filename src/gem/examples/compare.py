"""Compare the GEM reports of the example runs (LLM and reasoning effort): speed and report quality.

    python -m src.gem.examples.compare judge --judge <name> [--runs <WORK_ROOT>/examples]   # blind ratings -> judge_<name>.json
    python -m src.gem.examples.compare table [--runs <WORK_ROOT>/examples] [--out <repo>/example/llm_comparison.csv]

Conditions (run directories <runs>/<condition>/<volume>/, written by `python -m src.common.infer --rag` on the selected
volumes): qwen_none, qwen_low (the reported setting), qwen_medium, qwen_xhigh (local Qwen3.8-27B at that reasoning
effort) and claude (Claude Opus 5.5, CTERG_LLM_BASE_URL=claude-cli). The main reports are identical in all of them; only
the GEM report differs.

Quality, measured without ground truth, on what each run returned:
- rule checks: explanations kept by the faithfulness gate, LLM summary kept, reply parsed, statements ending in a
  citation, explanations citing the claim's own evidence, numbers that match the cited evidence (probability or
  threshold, at the precision written), explanations of present findings that add a knowledge relation [K#], prompt
  rules kept (at most three sentences, never "absent", summary at most two sentences), words per explanation;
- blind ratings: a judge LLM (the one of the current CTERG_LLM_* settings) sees the context the writers were given and
  the GEM reports of one volume as delivered (template text where the gate replaced the LLM text), labelled A-E in a
  shuffled order, and rates each 1-5 on faithfulness, completeness, clarity, usefulness and overall. Each volume is rated
  in two orders (the second the reverse of the first) and the two ratings are averaged, against position bias. The
  verdict judge is GPT-6.1-Sol (OpenAI, through the Codex CLI: CTERG_LLM_BASE_URL=codex-cli), a model that wrote none of
  the rated reports; Claude Opus 5.5 and Qwen3.8-27B each wrote some of them and may prefer their own text.
Speed: the times recorded by each run (timing.json) and the LLM tokens of its cache (intermediate/llm_cache.jsonl).
The table has one row per condition; judge columns are empty until that judge has rated.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import random
import re
import statistics as st
from pathlib import Path

from src.common import paths
from src.common import clinical_f1 as metric
from src.gem import rag

# condition -> (LLM, reasoning effort)
CONDITIONS = {"qwen_none": ("Qwen3.8-27B", "none"), "qwen_low": ("Qwen3.8-27B", "low"),
              "qwen_medium": ("Qwen3.8-27B", "medium"), "qwen_xhigh": ("Qwen3.8-27B", "xhigh"),
              "claude": ("Claude Opus 5.5", "low")}
VERDICT_JUDGE = "gpt-6.1-sol"  # the independent judge: wrote none of the rated reports
JUDGES = ("claude-opus-5.5", "gpt-6.1-sol", "qwen3.8-27b")
CRITERIA = ("faithfulness", "completeness", "clarity", "usefulness", "overall")
JUDGE_SYSTEM = """You are an expert thoracic radiologist rating explanation reports written for an automatically generated chest CT report.
You receive (1) the context every writer was given: the report's claim sentences, each with evidence items [E#] (the image model's decision for a finding: state, calibrated probability, threshold, support label) and knowledge relations [K#] from textbooks, and the evidence-present findings the report does not mention; (2) several explanation reports of the same CT report, labelled with letters. Each has a summary and one explanation per claim sentence. The writers were told to use only the context, cite [E#]/[K#] after every sentence, state the evidence (state, probability, threshold), add at most one knowledge relation for present findings, and be concise.
Rate every report independently from 1 (poor) to 5 (excellent) on:
- faithfulness: every statement matches the context (states, numbers, labels); nothing added beyond it; knowledge is worded as context, not as a diagnosis;
- completeness: every claim sentence is explained with its evidence; knowledge is used where it helps; the summary covers the report;
- clarity: easy to read, precise, concise, well organised;
- usefulness: how much it helps a radiologist see why the report says what it says;
- overall: your overall judgement.
Do not prefer longer text for its own sake. The letters and their order carry no meaning.
Answer with JSON only: {"<letter>": {"faithfulness": <1-5>, "completeness": <1-5>, "clarity": <1-5>, "usefulness": <1-5>, "overall": <1-5>, "note": "<at most 20 words>"}, ...}"""
COLUMNS = ["run", "llm", "reasoning_effort", "date", "volumes", "main_report_ready_s_mean", "gem_report_ready_s_mean",
           "gem_report_ready_s_sd", "gem_report_ready_s_min", "gem_report_ready_s_max", "llm_step_s_mean", "llm_calls",
           "output_tokens_mean", "reasoning_tokens_mean", "words_mean", "explanations", "kept_by_gate", "llm_summaries",
           "statements", "statements_cited", "numbers", "numbers_correct"] + [f"{j}_{c}" for j in JUDGES for c in CRITERIA]
_NUM = re.compile(r"(?<![\w.])(\d+\.\d+)(?![\w.])")


def load(runs: Path, key: str, volume: str) -> tuple[dict, dict]:
    d = runs / key / volume
    return json.loads((d / "explanation.json").read_text(encoding="utf-8")), json.loads((d / "timing.json").read_text())


def delivered(bundle: dict) -> str:
    """The GEM report as delivered: summary + one explanation per claim sentence (LLM or template text)."""
    r = bundle["rag"]
    text = {s["index"]: s["text"] for s in bundle["sentences"]}
    lines = [f"Summary: {r['summary']}"]
    lines += [f"{e['sentence_index']}. \"{text[e['sentence_index']]}\" -> {e['text']}" for e in r["explanations"]]
    return "\n".join(lines)


def numbers_ok(text: str, items: dict) -> tuple[int, int]:
    """(numbers matching a value of the cited evidence, rounded or truncated to the precision written, numbers written)."""
    values = []
    for i in rag._cited(text):
        for v in (items.get(i, {}), items.get(i, {}).get("region") or {}):
            values += [v[k] for k in ("calibrated_probability", "threshold") if v.get(k) is not None]
    nums = _NUM.findall(text)

    def match(n, x):
        digits = len(n.split(".")[1])
        return abs(float(n) - x) <= 0.5 * 10 ** -digits + 1e-9 or abs(float(n) - int(x * 10 ** digits) / 10 ** digits) < 1e-9

    return sum(any(match(n, x) for x in values) for n in nums), len(nums)


def rule_checks(bundle: dict) -> dict:
    r, items = bundle["rag"], bundle["rag"]["context"]
    rows = r["explanations"]
    llm = [e for e in rows if e.get("llm_text")]
    hit = tot = 0
    for e in llm:
        h, t = numbers_ok(e["llm_text"], items)
        hit, tot = hit + h, tot + t
    present = [e for e in llm if any(items.get(i, {}).get("evidence_state") == "present" for i in rag._cited(e["llm_text"]) if i.startswith("E"))]
    sents = [len([x for x in metric._SENT_SPLIT.split(e["llm_text"].strip()) if x.strip()]) for e in llm]
    summary_sents = len([x for x in metric._SENT_SPLIT.split(r["summary"].strip()) if x.strip()]) if r["summary_source"] == "llm" else None
    return {"explanations": len(rows), "kept": sum(e["source"] == "llm" for e in rows), "summary_llm": r["summary_source"] == "llm",
            "parse_ok": bool(r["parse_ok"]), "llm_texts": len(llm),
            "statements": sum(e["statements"] for e in llm), "statements_cited": sum(e["statements_cited"] for e in llm),
            "own_evidence": sum(e["cites_own_evidence"] for e in rows), "numbers_ok": hit, "numbers": tot,
            "unrounded": sum(len(n.split(".")[1]) > 3 for e in llm for n in _NUM.findall(e["llm_text"])),
            "present_explanations": len(present), "present_with_knowledge": sum(any(i.startswith("K") for i in rag._cited(e["llm_text"])) for e in present),
            "within_3_sentences": sum(n <= 3 for n in sents), "says_absent": sum(bool(re.search(r"\babsent\b", e["llm_text"], re.I)) for e in llm),
            "summary_within_2": None if summary_sents is None else summary_sents <= 2,
            "words": [len(e["llm_text"].split()) for e in llm]}


def tokens(run_dir: Path) -> list[dict]:
    path = run_dir / "intermediate" / "llm_cache.jsonl"
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        u = json.loads(line).get("usage") or {}
        out.append({"output": u.get("completion_tokens", u.get("output_tokens")),
                    "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens")})
    return out


# ---- blind judge ---------------------------------------------------------------------------------------------
def validated(data: dict, letters: dict) -> dict:
    """{condition: scores} when the reply rates exactly the given letters, each on every criterion with an integer 1-5."""
    if not isinstance(data, dict) or set(data) != set(letters):
        raise ValueError("letters")
    out = {}
    for l, k in letters.items():
        row = data[l]
        if not all(type(row[c]) is int and 1 <= row[c] <= 5 for c in CRITERIA):
            raise ValueError(f"scores of {l}")
        out[k] = {c: row[c] for c in CRITERIA} | {"note": str(row.get("note", ""))}
    return out


def judge(name: str, volumes: list[str], runs: Path, effort: str | None, max_tokens: int | None) -> dict:
    llm = rag.LLM(runs / f"judge_{name}_cache.jsonl", effort=effort, max_tokens=max_tokens)
    llm.cache_path.parent.mkdir(parents=True, exist_ok=True)
    keys, ratings = list(CONDITIONS), {}
    for volume in volumes:
        bundles = {k: load(runs, k, volume)[0] for k in keys}
        context = rag.build_prompt(rag.build_context(bundles[keys[0]]))[1]["content"]
        first = keys[:]
        random.Random(f"{volume}-order").shuffle(first)
        for order_name, order in (("order1", first), ("order2", first[::-1])):
            letters = {chr(65 + i): k for i, k in enumerate(order)}
            body = "CONTEXT:\n" + context + "\n\n" + "\n\n".join(f"REPORT {l}:\n{delivered(bundles[k])}" for l, k in letters.items())
            messages = [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": body}]
            scores = None
            for extra in ([], [{"role": "user", "content": "Return only the JSON object described above."}]):
                reply = llm.chat(messages + extra) or ""
                try:
                    scores = validated(json.loads(reply[reply.find("{"):reply.rfind("}") + 1]), letters)
                    break
                except (ValueError, KeyError, TypeError):
                    continue
            ratings.setdefault(volume, {})[order_name] = {"letters": letters, "scores": scores}
            print(f"{name} {volume} {order_name}: {'ok' if scores else 'unparsed'}", flush=True)
    missing = [f"{v} {o}" for v in volumes for o in ("order1", "order2") if not ratings[v][o]["scores"]]
    if missing:  # a verdict must rest on every volume in both orders; nothing is written otherwise
        raise SystemExit(f"judge {name}: no valid rating for {', '.join(missing)}; rerun (valid replies are cached)")
    record = {"judge": name, "model": llm.server_model or llm.model, "parameters": llm.params(), "system_prompt": JUDGE_SYSTEM,
              "calls": llm.calls, "cache_hits": llm.hits, "ratings": ratings}
    (runs / f"judge_{name}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return record


# ---- table ---------------------------------------------------------------------------------------------------
def run_date(runs: Path, key: str, volumes: list[str]) -> str:
    stamp = max((runs / key / v / "timing.json").stat().st_mtime for v in volumes)
    return datetime.datetime.fromtimestamp(stamp).date().isoformat()


def judge_means(path: Path, volumes: list[str]) -> dict:
    """{condition: {criterion: mean over volumes and the two orders}} of one judge file."""
    j = json.loads(path.read_text(encoding="utf-8"))
    complete = all(j["ratings"].get(v, {}).get(o, {}).get("scores") for v in volumes for o in ("order1", "order2"))
    if j["judge"] == VERDICT_JUDGE and not complete:
        raise SystemExit(f"{path.name}: the verdict judge must rate every volume in both orders")
    out = {}
    for key in CONDITIONS:
        per = {c: [] for c in CRITERIA}
        for v in volumes:
            orders = [o["scores"][key] for o in j["ratings"].get(v, {}).values() if o["scores"]]
            for c in CRITERIA:
                if orders:
                    per[c].append(st.mean(o[c] for o in orders))
        out[key] = {c: round(float(st.mean(per[c])), 2) if per[c] else "" for c in CRITERIA}
    return out


def table(volumes: list[str], runs: Path, out: Path) -> None:
    ratings = {n: judge_means(runs / f"judge_{n}.json", volumes) for n in JUDGES if (runs / f"judge_{n}.json").is_file()}
    rows = []
    for key, (llm_name, effort) in CONDITIONS.items():
        checks, times, toks = [], [], []
        for v in volumes:
            bundle, timing = load(runs, key, v)
            checks.append(rule_checks(bundle))
            times.append(timing)
            toks += tokens(runs / key / v)
        total = {k: sum(c[k] for c in checks) for k in ("explanations", "kept", "summary_llm", "statements", "statements_cited", "numbers_ok", "numbers")}
        words = [w for c in checks for w in c["words"]]
        gem = [t["ready_seconds"]["gem_report"] for t in times]
        output = [t["output"] for t in toks if t["output"] is not None]
        thinking = [t["reasoning"] for t in toks if t["reasoning"] is not None]
        row = {"run": key, "llm": llm_name, "reasoning_effort": effort, "date": run_date(runs, key, volumes), "volumes": len(volumes),
               "main_report_ready_s_mean": round(st.mean(t["ready_seconds"]["report"] for t in times), 2),
               "gem_report_ready_s_mean": round(st.mean(gem), 1), "gem_report_ready_s_sd": round(st.stdev(gem), 1),
               "gem_report_ready_s_min": min(gem), "gem_report_ready_s_max": max(gem),
               "llm_step_s_mean": round(st.mean(t["seconds"]["rag"] for t in times), 1),
               "llm_calls": sum(t.get("llm_calls") or 0 for t in times),
               "output_tokens_mean": round(st.mean(output)) if output else "", "reasoning_tokens_mean": round(st.mean(thinking)) if thinking else "",
               "words_mean": round(st.mean(words), 1) if words else "", "explanations": total["explanations"], "kept_by_gate": total["kept"],
               "llm_summaries": total["summary_llm"], "statements": total["statements"], "statements_cited": total["statements_cited"],
               "numbers": total["numbers"], "numbers_correct": total["numbers_ok"]}
        for name in JUDGES:
            for c in CRITERIA:
                row[f"{name}_{c}"] = ratings[name][key][c] if name in ratings else ""
        rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")


def main() -> int:
    examples = paths.WORK_ROOT / "examples"
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--runs", type=Path, default=examples, help="directory of the condition run directories")
    common.add_argument("--selection", type=Path, default=examples / "selection.json")
    j = sub.add_parser("judge", parents=[common], help="blind ratings by the LLM of the current CTERG_LLM_* settings")
    j.add_argument("--judge", required=True, help="name the ratings are stored under, e.g. gpt-6.1-sol")
    j.add_argument("--reasoning-effort")
    j.add_argument("--llm-max-tokens", type=int)
    t = sub.add_parser("table", parents=[common], help="rule checks, timings and judge ratings -> CSV")
    t.add_argument("--out", type=Path, default=paths.REPO_ROOT / "example" / "llm_comparison.csv")
    args = parser.parse_args()
    volumes = json.loads(args.selection.read_text(encoding="utf-8"))["selected"]
    if args.command == "judge":
        judge(args.judge, volumes, args.runs, args.reasoning_effort, args.llm_max_tokens)
    else:
        table(volumes, args.runs, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
