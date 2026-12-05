"""One token per evidence slot: slot/family identity + Fourier MLP of the probability + state/bin embeddings.

Cells that carry no probability (unknown / missing) never reach the value path: their probability
is replaced by a neutral constant before any arithmetic (keeps logit finite and gradients clean)
and they receive a learned `no_evidence` vector instead.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from src.ecw.conditioning import NUM_FAMILIES, PROBABILITY, STATE_NAMES, UNCERTAINTY

PROBABILITY_EPSILON = 1e-6
NEUTRAL_PROBABILITY = 0.5
FOURIER_BANDS = 8
PROBABILITY_BINS = 10


def fourier_features(values: torch.Tensor, bands: int) -> torch.Tensor:
    """(..., k) -> (..., k * 2 * bands) sinusoidal bands at frequencies 2^i * pi."""
    scales = (2.0 ** torch.arange(bands, device=values.device, dtype=values.dtype)) * math.pi
    scaled = values.unsqueeze(-1) * scales
    return torch.cat([scaled.sin(), scaled.cos()], dim=-1).flatten(start_dim=-2)


class EvidenceTokenProjector(nn.Module):
    def __init__(self, num_slots: int, d_model: int, dropout: float) -> None:
        super().__init__()
        self.num_states = len(STATE_NAMES)
        self.slot_embedding = nn.Embedding(num_slots, d_model)
        self.family_embedding = nn.Embedding(NUM_FAMILIES, d_model)
        self.no_evidence = nn.Parameter(torch.zeros(d_model))
        # probability, logit(probability), uncertainty -> Fourier bands -> MLP
        width = 3 * 2 * FOURIER_BANDS
        self.continuous = nn.Sequential(
            nn.Linear(width, 2 * d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(2 * d_model, d_model))
        self.state_embedding = nn.Embedding(self.num_states, d_model)
        # One extra bin for "no probability to bin", so unavailable cells do not land in bin 0.
        self.bin_embedding = nn.Embedding(PROBABILITY_BINS + 1, d_model)
        self.norm = nn.LayerNorm(d_model)
        for embedding in (self.slot_embedding, self.family_embedding,
                          self.state_embedding, self.bin_embedding):
            nn.init.normal_(embedding.weight, std=0.02)
        nn.init.normal_(self.no_evidence, std=0.02)

    def forward(self, value: torch.Tensor, state: torch.Tensor, available: torch.Tensor,
                family: torch.Tensor, slot: torch.Tensor) -> torch.Tensor:
        """value (B,S,C), state/available (B,S), family/slot (S,) -> tokens (B,S,d_model)."""
        batch, slots = state.shape
        tokens = (self.slot_embedding(slot.unsqueeze(0).expand(batch, slots))
                  + self.family_embedding(family.unsqueeze(0).expand(batch, slots)))
        tokens = tokens + self._continuous(value, available) + self._categorical(value, state, available)
        tokens = tokens + torch.where(
            available.unsqueeze(-1),
            torch.zeros((), dtype=tokens.dtype, device=tokens.device),
            self.no_evidence.to(tokens.dtype))
        return self.norm(tokens)

    def _continuous(self, value: torch.Tensor, available: torch.Tensor) -> torch.Tensor:
        probability = torch.where(
            available, value[..., PROBABILITY],
            torch.full_like(value[..., PROBABILITY], NEUTRAL_PROBABILITY),
        ).clamp(PROBABILITY_EPSILON, 1.0 - PROBABILITY_EPSILON)
        uncertainty = torch.where(
            available, value[..., UNCERTAINTY], torch.zeros_like(value[..., UNCERTAINTY]))
        logit = torch.log(probability) - torch.log1p(-probability)
        scalars = torch.stack([probability, logit / 8.0, uncertainty], dim=-1)
        projected = self.continuous(fourier_features(scalars, FOURIER_BANDS))
        return torch.where(
            available.unsqueeze(-1), projected,
            torch.zeros((), dtype=projected.dtype, device=projected.device))

    def _categorical(self, value: torch.Tensor, state: torch.Tensor,
                     available: torch.Tensor) -> torch.Tensor:
        index = torch.clamp((value[..., PROBABILITY] * PROBABILITY_BINS).long(), 0, PROBABILITY_BINS - 1)
        index = torch.where(available, index, torch.full_like(index, PROBABILITY_BINS))
        return self.state_embedding(state) + self.bin_embedding(index)
