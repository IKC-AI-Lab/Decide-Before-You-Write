"""Knowledge context from the sanitised GEM knowledge base (relations between a finding and related concepts)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

KB_PATH = Path(__file__).with_name("kb") / "gem_kb.json"
PHRASE = {
    "associated_with": "is associated with", "suggests": "suggests", "differential_of": "is in the differential of",
    "supports": "supports", "excludes": "excludes",
}


@lru_cache(maxsize=None)
def load(path: Path = KB_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def context(finding: str, limit: int = 3, kb: dict | None = None) -> list[dict]:
    """The first `limit` relations stored for the finding (the build interleaves relation types)."""
    kb = kb or load()
    return [{"text": f"{e['s']} {PHRASE[e['r']]} {e['o']}", "relation": e["r"], "sources": e["src"]}
            for e in kb["findings"].get(finding, [])[:limit]]
