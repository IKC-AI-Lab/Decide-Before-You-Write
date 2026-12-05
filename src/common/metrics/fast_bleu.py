"""Per-sample BLEU equal to HuggingFace `evaluate` bleu (tokenizer_13a, smooth=True) without the evaluate overhead.

Used where BLEU is computed millions of times (the consensus step, `src.ecc.consensus`); the reported scores
still come from `reg2rg_protocol`.
"""
from __future__ import annotations

import collections
import math
import re

_RULES = [(re.compile(r"([\{-\~\[-\` -\&\(-\+\:-\@\/])"), r" \1 "), (re.compile(r"([^0-9])([\.,])"), r"\1 \2 "),
          (re.compile(r"([\.,])([^0-9])"), r" \1 \2"), (re.compile(r"([0-9])(-)"), r"\1 \2 ")]


def tokens(text: str) -> list[str]:
    """sacrebleu's 13a tokenisation, as used by `evaluate` bleu."""
    line = str(text).replace("<skipped>", "").replace("-\n", "").replace("\n", " ")
    if "&" in line:
        line = line.replace("&quot;", '"').replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    line = f" {line} "
    for pattern, replacement in _RULES:
        line = pattern.sub(replacement, line)
    return line.split()


def bleu(hypothesis: list[str], reference: list[str], order: int = 4) -> float:
    """Smoothed BLEU of one tokenised hypothesis against one tokenised reference."""
    log_sum = 0.0
    for n in range(1, order + 1):
        hyp = collections.Counter(tuple(hypothesis[i:i + n]) for i in range(len(hypothesis) - n + 1))
        ref = collections.Counter(tuple(reference[i:i + n]) for i in range(len(reference) - n + 1))
        log_sum += math.log((sum((hyp & ref).values()) + 1.0) / (max(len(hypothesis) - n + 1, 0) + 1.0))
    ratio = len(hypothesis) / max(len(reference), 1)
    penalty = 1.0 if ratio > 1 else (math.exp(1 - 1 / ratio) if ratio > 0 else 0.0)
    return math.exp(log_sum / order) * penalty


def ngram_counts(words: list[str], order: int = 4) -> tuple[int, list[collections.Counter]]:
    """Length and 1..order-gram counts of one tokenised text, for scoring it many times (`bleu_counts`)."""
    return len(words), [collections.Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
                        for n in range(1, order + 1)]


def bleu_counts(hypothesis: tuple, reference: tuple, order: int = 4) -> float:
    """`bleu` from the `ngram_counts` of both texts: the same value, without recounting a reused text."""
    hyp_length, hyp_grams = hypothesis
    ref_length, ref_grams = reference
    log_sum = 0.0
    for n in range(1, order + 1):
        ref = ref_grams[n - 1]
        matched = sum(min(count, ref[gram]) for gram, count in hyp_grams[n - 1].items() if gram in ref)
        log_sum += math.log((matched + 1.0) / (max(hyp_length - n + 1, 0) + 1.0))
    ratio = hyp_length / max(ref_length, 1)
    penalty = 1.0 if ratio > 1 else (math.exp(1 - 1 / ratio) if ratio > 0 else 0.0)
    return math.exp(log_sum / order) * penalty
