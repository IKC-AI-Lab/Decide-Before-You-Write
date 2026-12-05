"""RAG layer of GEM: retrieval = the volume's explanation bundle (evidence + knowledge relations), generation = an
OpenAI-compatible LLM, then a deterministic faithfulness gate; failing explanations fall back to the template text.
Post-scoring only: GEM never changes a report or a decision.

Backend (CTERG_LLM_BASE_URL):
  <url>      any OpenAI-compatible server; CTERG_LLM_MODEL, CTERG_LLM_API_KEY
  claude-cli the Claude Code CLI (`claude -p`, no tools, no settings); CTERG_LLM_MODEL names the model
  codex-cli  the Codex CLI (`codex exec`, read-only sandbox, empty working directory, isolated CODEX_HOME)
The CLI backends have no temperature or seed setting, so their replies are not guaranteed to repeat.
Reasoning effort: --reasoning-effort / CTERG_LLM_REASONING_EFFORT (default low), passed through as the backend's own
setting; accepted values depend on the backend. On an OpenAI-compatible server thinking tokens count toward max_tokens
(--llm-max-tokens / CTERG_LLM_MAX_TOKENS, default 4096); an exhausted budget gives an empty reply and the template text.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

from src.common import clinical_f1 as metric
from src.gem import assemble, claims as claimlib

SYSTEM = """You write expert explanations of the sentences of an automatically generated chest CT report.
You receive, for one report, its labelled claim sentences. Each has evidence items [E#] (the model's own decision for the finding: state, calibrated probability, threshold, support label) and knowledge relations [K#] (textbook relations, source book in brackets).
Rules:
1. Use ONLY the provided evidence and knowledge. Never introduce a finding, diagnosis, measurement or number that is not in the context.
2. Every factual statement must end with bracketed ids of the items it rests on, for example [E1] or [E1, K2]. EVERY sentence of your text, including the first and any short one, must itself end with at least one id; do not write a sentence without ids.
3. Never contradict an evidence state. To say a finding is absent write "is not present", never "absent".
4. If the support label is contradicted or unsupported, write "not supported by the model's evidence" in the explanation, then state the evidence in one sentence.
5. If supported or weakly_supported, state the evidence (state, probability, threshold; say it is near the threshold when weakly_supported) and, only for a finding decided present, you may add one related knowledge relation, worded as context, not as a diagnosis.
6. Be concise: one to three sentences per explanation. Skip sentences that are not in the list. Add a "summary" of at most two sentences, also with citations.
Answer with JSON only: {"summary": "...", "explanations": [{"sentence_index": <int>, "explanation": "...", "citations": ["E1", "K1"]}]}"""
PROMPT_HASH = hashlib.sha256(SYSTEM.encode()).hexdigest()[:16]
_CITE = re.compile(r"\[\s*([EK]\d+(?:\s*,\s*[EK]\d+)*)\s*\]")
NOT_SUPPORTED = "not supported by the model's evidence"
CLAUDE_CLI = "claude-cli"  # CTERG_LLM_BASE_URL value: Claude through the Claude Code CLI
CODEX_CLI = "codex-cli"  # CTERG_LLM_BASE_URL value: GPT through the Codex CLI
DEFAULT_MODEL = {CLAUDE_CLI: "claude-opus-5-5", CODEX_CLI: "gpt-6.1-sol"}


# ---- retrieval -----------------------------------------------------------------------------------------------
def build_context(bundle: dict) -> dict:
    """Number evidence items [E#] and knowledge relations [K#] of a bundle; returns {items, sentences, summary_ids}."""
    items, kb_ids, sents = {}, {}, []
    for s in bundle["sentences"]:
        if not s["claims"]:
            continue
        entry = {"sentence_index": s["index"], "sentence": s["text"], "claims": []}
        for c in s["claims"]:
            eid = f"E{sum(i.startswith('E') for i in items) + 1}"
            items[eid] = {k: c[k] for k in ("finding", "polarity", "label", "evidence_state", "calibrated_probability", "threshold")}
            items[eid]["report_says"] = items[eid].pop("polarity")
            if c["region"]:
                items[eid]["region"] = c["region"]
            ks = []
            for k in c["knowledge"]:
                kid = kb_ids.setdefault((c["finding"], k["text"]), f"K{len(kb_ids) + 1}")
                items[kid] = {"text": k["text"], "sources": k["sources"]}
                ks.append(kid)
            entry["claims"].append({"id": eid, **{k: items[eid][k] for k in items[eid]}, "knowledge": ks})
        sents.append(entry)
    extra = []
    for m in bundle["evidence_present_not_mentioned"]:
        eid = f"E{sum(i.startswith('E') for i in items) + 1}"
        items[eid] = {"finding": m["finding"], "report_says": "not mentioned", "evidence_state": "present",
                      "calibrated_probability": m["calibrated_probability"], "threshold": m["threshold"]}
        extra.append(eid)
    return {"items": items, "sentences": sents, "not_mentioned": extra}


def build_prompt(ctx: dict) -> list[dict]:
    """Chat messages; the user message is the context and nothing else."""
    body = {"sentences": [{**s, "claims": [{**c, "knowledge": [{"id": k, **ctx["items"][k]} for k in c["knowledge"]]} for c in s["claims"]]}
                          for s in ctx["sentences"]],
            "evidence_present_but_not_mentioned_in_report": [{"id": e, **ctx["items"][e]} for e in ctx["not_mentioned"]]}
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": json.dumps(body, ensure_ascii=False)}]


# ---- generation ----------------------------------------------------------------------------------------------
class LLM:
    """Minimal OpenAI-compatible chat client (stdlib), response cache keyed by sha256 of the request, retries with backoff."""

    def __init__(self, cache_path: Path, base_url=None, model=None, api_key=None, effort=None, max_tokens=None, timeout=300, retries=3):
        self.base = (base_url or os.environ["CTERG_LLM_BASE_URL"]).rstrip("/")
        self.model = model or os.environ.get("CTERG_LLM_MODEL", DEFAULT_MODEL.get(self.base, "Qwen/Qwen3.8-27B"))
        self._key = api_key or os.environ.get("CTERG_LLM_API_KEY", "")
        self.effort = effort or os.environ.get("CTERG_LLM_REASONING_EFFORT") or "low"
        self.max_tokens = int(max_tokens or os.environ.get("CTERG_LLM_MAX_TOKENS") or 4096)
        self.timeout, self.retries = timeout, retries
        self.cache_path, self.lock = Path(cache_path), threading.Lock()
        self.cache, self.hits, self.latencies, self.server_model, self.calls = {}, 0, [], None, 0
        if self.cache_path.is_file():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.cache[row["key"]] = row

    def params(self) -> dict:
        if self.base in (CLAUDE_CLI, CODEX_CLI):
            return {"model": self.model, "backend": self.base, "reasoning_effort": self.effort}
        return {"model": self.model, "temperature": 0, "seed": 0, "reasoning_effort": self.effort, "max_tokens": self.max_tokens}

    def key(self, messages) -> str:
        return hashlib.sha256(json.dumps([messages, self.params()], sort_keys=True).encode()).hexdigest()

    def _post(self, messages) -> dict:
        if self.base == CLAUDE_CLI:
            return self._claude_cli(messages)
        if self.base == CODEX_CLI:
            return self._codex_cli(messages)
        req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps({**self.params(), "messages": messages}).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def _claude_cli(self, messages) -> dict:
        """One headless Claude Code call: the system message as the system prompt, the user message on stdin; no tools,
        no MCP servers, no settings files, run in an empty directory so no project file enters the context."""
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        user = "\n\n".join(m["content"] for m in messages if m["role"] != "system")
        env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE" and not k.startswith("CLAUDE_CODE_")}
        cmd = ["claude", "-p", "--model", self.model, "--effort", self.effort, "--output-format", "json", "--tools", "",
               "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence", "--system-prompt", system]
        with tempfile.TemporaryDirectory() as cwd:
            done = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=self.timeout, cwd=cwd, env=env, check=True)
        reply = json.loads(done.stdout)
        if reply.get("is_error"):
            raise RuntimeError(str(reply.get("result"))[:200])
        return {"choices": [{"message": {"content": reply["result"]}}], "model": next(iter(reply.get("modelUsage") or {}), self.model),
                "usage": reply.get("usage")}

    def _codex_cli(self, messages) -> dict:
        """One headless Codex call: the system message as developer instructions, the user message on stdin; read-only
        sandbox in an empty directory, no saved session, and a fresh CODEX_HOME holding only a link to the user's login."""
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        user = "\n\n".join(m["content"] for m in messages if m["role"] != "system")
        login = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex") / "auth.json"
        env = {k: v for k, v in os.environ.items() if not k.startswith("CODEX_")}
        with tempfile.TemporaryDirectory() as tmp:
            cwd, home, last = Path(tmp) / "cwd", Path(tmp) / "home", Path(tmp) / "last.txt"
            cwd.mkdir()
            home.mkdir()
            (home / "auth.json").symlink_to(login)
            cmd = ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", "-C", str(cwd), "-m", self.model,
                   "-c", f"model_reasoning_effort={self.effort}", "-c", "developer_instructions=" + json.dumps(system),
                   "--json", "-o", str(last), "-"]
            done = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=self.timeout, cwd=cwd,
                                  env=env | {"CODEX_HOME": str(home)}, check=True)
            content = last.read_text(encoding="utf-8") if last.is_file() else ""
        usage = {}
        for line in done.stdout.splitlines():
            if '"turn.completed"' in line:
                usage = json.loads(line).get("usage") or {}
        return {"choices": [{"message": {"content": content}}], "model": self.model,
                "usage": {"prompt_tokens": usage.get("input_tokens"), "completion_tokens": usage.get("output_tokens"),
                          "completion_tokens_details": {"reasoning_tokens": usage.get("reasoning_output_tokens")}}}

    def chat(self, messages) -> str | None:
        """Assistant content, or None when every attempt failed."""
        key = self.key(messages)
        with self.lock:
            if key in self.cache:
                self.hits += 1
                return self.cache[key]["content"]
        for attempt in range(self.retries):
            started = time.time()
            try:
                data = self._post(messages)
                content = data["choices"][0]["message"].get("content") or ""
            except urllib.error.HTTPError as err:  # a rejected request (e.g. an effort the server does not take) never succeeds
                if 400 <= err.code < 500 and err.code not in (408, 429):
                    raise RuntimeError(f"LLM server rejected the request ({err.code}): {err.read()[:300].decode(errors='replace')}") from None
                time.sleep(2 ** attempt * 2)
                continue
            except Exception:  # network, HTTP, malformed body: back off and retry
                time.sleep(2 ** attempt * 2)
                continue
            if not content.strip() and (data.get("choices") or [{}])[0].get("finish_reason") == "length":
                print(f"LLM: max_tokens={self.max_tokens} used up by thinking at effort {self.effort}, empty reply; "
                      "raise --llm-max-tokens", file=sys.stderr, flush=True)
            row = {"key": key, "content": content, "server_model": data.get("model"), "seconds": round(time.time() - started, 2),
                   "usage": data.get("usage"), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
            with self.lock:
                self.cache[key] = row
                self.calls += 1
                self.latencies.append(row["seconds"])
                self.server_model = self.server_model or row["server_model"]
                with self.cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
            return content
        return None


def parse(content: str | None) -> dict | None:
    """{summary, explanations:[{sentence_index, explanation, citations}]} from the reply, or None."""
    if not content:
        return None
    text = re.sub(r"```(?:json)?", "", content)
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start:end + 1])
        rows = {int(e["sentence_index"]): {"explanation": str(e["explanation"]).strip(), "citations": [str(c) for c in e.get("citations", [])]}
                for e in data["explanations"]}
        return {"summary": str(data.get("summary", "")).strip(), "explanations": rows}
    except (ValueError, KeyError, TypeError):
        return None


# ---- faithfulness gate ---------------------------------------------------------------------------------------
def _cited(text: str) -> set[str]:
    return {c.strip() for m in _CITE.findall(text) for c in m.split(",")}


def gate(text: str, citations: list[str], items: dict, own: dict | None = None, allowed: set | None = None) -> list[str]:
    """Reasons an explanation is unfaithful (empty = pass). `own`: {finding: item} of the sentence's claims (None for the summary)."""
    reasons = []
    if not text or not (_cited(text) | set(citations)) <= set(items):
        reasons.append("bad_citation")
    statements = [s for s in metric._SENT_SPLIT.split(text.strip()) if s.strip()]
    if not statements or any(not _CITE.search(s) for s in statements):
        reasons.append("uncited")
    plain = re.sub(r"\babsent\b", "not present", _CITE.sub("", text.lower()))
    plain = re.sub(r"\w*sistent\w*", "agreeing", plain)  # "consistent"/"persistent" contain the scorer's pattern "stent"
    mentioned = {f["finding"]: f["polarity"] for f in claimlib.sentence_findings(plain)}
    present = {f for f, v in metric.label_text(plain).items() if v}
    for finding, item in (own or {}).items():
        if item["label"] in ("contradicted", "unsupported"):
            if NOT_SUPPORTED not in plain:
                reasons.append("contradiction")      # a contradicted/unsupported claim must be flagged as such
        elif finding in mentioned and (finding in present) != (item["evidence_state"] == "present"):
            reasons.append("contradiction")
    if own is not None and any(f not in own and f not in (allowed or set()) for f in mentioned):
        reasons.append("out_of_context")
    return reasons


def kb_findings(ids, items) -> set[str]:
    return {f["finding"] for i in ids for f in claimlib.sentence_findings(items[i]["text"].lower())}


def explain_rag(bundle: dict, llm: LLM) -> dict:
    """The `rag` record of one volume: per-sentence text (LLM or template), gate reasons, summary, context, call info."""
    ctx = build_context(bundle)
    out = {"model": llm.model, "prompt_hash": PROMPT_HASH, "context": ctx["items"], "explanations": [], "parse_ok": None}
    if not ctx["sentences"]:
        return {**out, "summary": "No sentence of the report names a finding.", "summary_source": "template", "parse_ok": True}
    messages = build_prompt(ctx)
    parsed = parse(llm.chat(messages))
    if parsed is None:  # one retry with a different request (temperature 0 would repeat the same reply)
        parsed = parse(llm.chat(messages + [{"role": "user", "content": "Return only the JSON object described above."}]))
    out["parse_ok"] = parsed is not None
    template = {s["index"]: " ".join(assemble._claim_line(s["index"], c, bundle["margin"])[2:] for c in s["claims"]) for s in bundle["sentences"]}
    for s in ctx["sentences"]:
        i = s["sentence_index"]
        row = (parsed or {}).get("explanations", {}).get(i)
        own = {c["finding"]: ctx["items"][c["id"]] for c in s["claims"]}
        reasons = ["parse"] if parsed is None else ["missing"] if row is None else gate(
            row["explanation"], row["citations"], ctx["items"], own,
            set(own) | kb_findings([k for c in s["claims"] for k in c["knowledge"]], ctx["items"]))
        sentences = [x for x in metric._SENT_SPLIT.split(row["explanation"].strip()) if x.strip()] if row else []
        out["explanations"].append({
            "sentence_index": i, "source": "template" if reasons else "llm", "text": template[i] if reasons else row["explanation"],
            "citations": [] if reasons else sorted(_cited(row["explanation"]) | set(row["citations"])),
            "gate_reasons": sorted(set(reasons)), "llm_text": row["explanation"] if row else None,
            "statements": len(sentences), "statements_cited": sum(bool(_CITE.search(x)) for x in sentences),
            "cites_own_evidence": bool(row) and not reasons and all(c["id"] in _cited(row["explanation"]) for c in s["claims"])})
    summary = (parsed or {}).get("summary", "")
    out["summary_reasons"] = gate(summary, [], ctx["items"], {}, set(f["finding"] for e in ctx["items"].values() for f in [e] if "finding" in e)) \
        if summary else ["parse"]
    counts = ", ".join(f"{n} {label.replace('_', ' ')}" for label, n in bundle["label_counts"].items() if n)
    out["summary_source"] = "template" if out["summary_reasons"] else "llm"
    out["summary"] = f"Claim sentences by label: {counts}." if out["summary_reasons"] else summary
    return out


# ---- statistics and rendering --------------------------------------------------------------------------------
def statistics(rags: list[dict], llm: LLM) -> dict:
    rows = [e for r in rags for e in r["explanations"]]
    reasons = Counter(x for e in rows for x in e["gate_reasons"])
    stm = sum(e["statements"] for e in rows)
    passed = sum(not e["gate_reasons"] for e in rows)
    lat = llm.latencies
    return {"volumes": len(rags), "volumes_with_claims": sum(bool(r["explanations"]) for r in rags), "explanations": len(rows),
            "llm_calls": llm.calls, "cache_hits": llm.hits, "mean_latency_s": round(sum(lat) / len(lat), 2) if lat else None,
            "gate_pass_rate": round(passed / len(rows), 4) if rows else None,
            "fallback_rate": round(1 - passed / len(rows), 4) if rows else None,
            "fallback_reasons": {k: reasons.get(k, 0) for k in ("bad_citation", "uncited", "contradiction", "out_of_context", "parse", "missing")},
            "statement_citation_coverage": round(sum(e["statements_cited"] for e in rows) / stm, 4) if stm else None,
            "explanations_citing_own_evidence": round(sum(e["cites_own_evidence"] for e in rows) / len(rows), 4) if rows else None,
            "summary_fallback_rate": round(sum(r.get("summary_source") == "template" for r in rags) / len(rags), 4) if rags else None,
            "parse_failures": sum(r["parse_ok"] is False for r in rags)}


def render_rag_markdown(bundle: dict, rag: dict, sources: dict) -> str:
    items = rag["context"]
    lines = [f"# Expert explanation (RAG) of the report for {bundle['volume']}", "",
             f"Explanations are written by an LLM from the model's evidence [E#] and textbook relations [K#] only, and kept only if "
             f"they pass a deterministic faithfulness gate; otherwise the template text is shown. Model: {rag['model']}.", "",
             f"**Summary.** {rag['summary']}", ""]
    by_index = {e["sentence_index"]: e for e in rag["explanations"]}
    notes = []
    for s in bundle["sentences"]:
        e = by_index.get(s["index"])
        if not e:
            continue
        labels = ", ".join(sorted({c["label"].replace("_", " ") for c in s["claims"]}))
        tag = "LLM" if e["source"] == "llm" else "template fallback: " + ", ".join(e["gate_reasons"])
        lines += [f"{s['index']}. \"{s['text']}\" - **{labels}**", f"   {e['text']} _({tag})_", ""]
        notes += [i for i in (e["citations"] or [k for k, v in items.items() if v.get("finding") in {c["finding"] for c in s["claims"]}]) if i not in notes]
    lines.append("## Evidence and knowledge cited")
    lines.append("")
    for i in sorted(set(notes), key=lambda x: (x[0] != "E", int(x[1:]))):
        v = items[i]
        if i[0] == "E":
            p = f"p = {v['calibrated_probability']:.3f}, threshold {v['threshold']:.3f}" if v.get("threshold") is not None and v.get("calibrated_probability") is not None else "no decided state"
            lines.append(f"- [{i}] {v['finding']}: evidence {v['evidence_state']} ({p}); report says {v['report_says']}.")
        else:
            lines.append(f"- [{i}] {v['text']} (" + "; ".join(sources.get(s, s) for s in v["sources"]) + ")")
    return "\n".join(lines + ["", f"_{assemble.NOTE}_", ""])
