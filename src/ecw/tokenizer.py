"""BioGPT BPE with the verbalised-evidence text prefix.

Sequence layout: [BOS] + prefix BPE padded with PAD to `prefix_slots` + [SEP] + report BPE + [EOS].
BioGPT has no separator token, so SEP is `<unk>` (never emitted by BPE of report text; also
filtered from the prefix), which makes the first `<unk>` of a decoded row the separator.
Requires `sacremoses` (HF BioGptTokenizer).
"""
from __future__ import annotations

from typing import List, Sequence, Tuple


class BioGPTTokenizer:
    def __init__(self, model_id: str, max_tokens: int, prefix_slots: int) -> None:
        from transformers import AutoTokenizer
        from src.ecw.model import BIOGPT_REVISION
        self.hf = AutoTokenizer.from_pretrained(model_id, revision=BIOGPT_REVISION)
        self.max_tokens = max_tokens
        self.prefix_slots = prefix_slots
        self.pad_id = self.hf.pad_token_id if self.hf.pad_token_id is not None else 1
        self.bos_id = self.hf.bos_token_id if self.hf.bos_token_id is not None else 0
        self.eos_id = self.hf.eos_token_id if self.hf.eos_token_id is not None else 2
        self.sep_id = self.hf.unk_token_id if self.hf.unk_token_id is not None else 3
        # Stored in checkpoints and compared on load: a different vocabulary would map
        # embedding rows onto other words and still generate fluent text.
        self.itos: List[str] = self.hf.convert_ids_to_tokens(list(range(len(self.hf))))
        self.prefix_length = prefix_slots + 2          # BOS + slots + SEP
        self._cache: dict = {}

    def __len__(self) -> int:
        return len(self.hf)

    def _prefix_ids(self, prefix: str) -> Tuple[int, ...]:
        found = self._cache.get(prefix)
        if found is None:
            ids = self.hf.encode(prefix or "", add_special_tokens=False)
            found = tuple(i for i in ids if i not in (self.sep_id, self.pad_id, self.bos_id, self.eos_id))
            self._cache[prefix] = found
        return found

    def prefix_tokens_needed(self, prefix: str) -> int:
        return len(self._prefix_ids(prefix))

    def encode(self, text: str, prefix: str) -> List[int]:
        """Full id sequence; the prefix is cut or PAD-filled to exactly `prefix_slots`."""
        body = self.hf.encode(text or "", add_special_tokens=False)
        slots = list(self._prefix_ids(prefix))[: self.prefix_slots]
        slots += [self.pad_id] * (self.prefix_slots - len(slots))
        head = [self.bos_id] + slots + [self.sep_id]
        room = self.max_tokens - len(head) - 1
        return head + body[:room] + [self.eos_id]

    def decode(self, ids: Sequence[int]) -> str:
        """Report text only: after SEP, up to the first EOS (the prefix is conditioning, not output)."""
        ids = [int(i) for i in ids]
        if self.sep_id in ids:
            ids = ids[ids.index(self.sep_id) + 1:]
        if self.eos_id in ids:
            ids = ids[:ids.index(self.eos_id)]
        keep = [i for i in ids if i not in (self.pad_id, self.bos_id)]
        return self.hf.decode(keep, skip_special_tokens=True).strip()
