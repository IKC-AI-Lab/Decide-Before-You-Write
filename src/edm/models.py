"""The region-token encoder (global + 10 coarse-region tokens on the 3D encoder) and the anatomy readout (per-anatomy
octant readout on the frozen region-token encoder)."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as functional

from src.edm.encoder.model import build_encoder


class RegionEncoderModel(nn.Module):
    """The 3D encoder head plus an attention-pooled summary of mask-pooled stage-4 region tokens, added through a gated
    projection."""

    def __init__(self, labels: int) -> None:
        super().__init__()
        self.encoder = build_encoder()
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Dropout(0.2), nn.Linear(512, labels))
        self.region_norm = nn.LayerNorm(512)
        self.region_attention = nn.Linear(512, 1)
        self.region_projection = nn.Linear(512, 512, bias=False)
        self.fusion_scale = nn.Parameter(torch.tensor(-2.0))
        nn.init.zeros_(self.region_projection.weight)  # starts as the 3D encoder model

    def forward(self, value: torch.Tensor, masks: torch.Tensor,
                available: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.encoder(value)[4]
        global_token = features.mean((2, 3, 4))
        weights = masks.clamp_min(0).unsqueeze(2)
        denominators = weights.sum((3, 4, 5)).clamp_min(1e-4)
        region_tokens = (features.unsqueeze(1) * weights).sum((3, 4, 5)) / denominators
        attention_logits = self.region_attention(self.region_norm(region_tokens)).squeeze(-1)
        attention_logits = attention_logits.masked_fill(available <= 0, -1e4)
        attention = torch.softmax(attention_logits, dim=1)
        regional_summary = (region_tokens * attention.unsqueeze(-1)).sum(1)
        fused = global_token + torch.sigmoid(self.fusion_scale) * self.region_projection(regional_summary)
        return self.head(fused), attention


def octant_tokens(features: torch.Tensor, masks: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
    """Pool each region into eight position-sensitive tokens: [batch, regions, 8, channels].

    A region is split about its own mask centroid along depth, height and width; the octants are pooled one at a
    time so the (batch, regions, 8, voxels) tensor is never materialised.
    """
    flat_masks = masks.clamp_min(0).flatten(2)
    weight = flat_masks.sum(-1).clamp_min(1e-4)
    centroid = torch.einsum("brx,ax->bra", flat_masks, coordinates) / weight.unsqueeze(-1)
    flat_features = features.flatten(2)
    tokens = []
    for octant in range(8):
        side = torch.ones_like(flat_masks)
        for axis in range(3):
            above = coordinates[axis].view(1, 1, -1) >= centroid[..., axis:axis + 1]
            side = side * (above if (octant >> axis) & 1 else ~above)
        sub = flat_masks * side
        denominator = sub.sum(-1).clamp_min(1e-4)
        tokens.append(torch.einsum("bcx,brx->brc", flat_features, sub) / denominator.unsqueeze(-1))
    return torch.stack(tokens, dim=2)


class RegionSupervisedModel(nn.Module):
    """The frozen region-token encoder plus per-anatomy position-sensitive cell logits, an attention vote per finding,
    and a gated fusion."""

    def __init__(self, labels: int, region_count: int, region_encoder_checkpoint: Path | None = None, encoder_stage: int = 3,
                 top_k: int = 4, fusion_logit_init: float = -1.0) -> None:
        """`region_encoder_checkpoint` initialises the frozen base before the new parameters are created (`cell_bias` copies the
        the region-token encoder head bias); omit it when a full anatomy readout state dict is loaded afterwards."""
        super().__init__()
        self.base = RegionEncoderModel(labels)
        if region_encoder_checkpoint is not None:
            self.base.load_state_dict(
                torch.load(region_encoder_checkpoint, map_location="cpu", weights_only=False)["model"], strict=True)
        for parameter in self.base.parameters():
            parameter.requires_grad = False
        self.encoder_stage = encoder_stage
        self.top_k = top_k
        dimension = 512 if encoder_stage == 4 else 256
        self.token_norm = nn.LayerNorm(dimension)
        self.label_queries = nn.Parameter(torch.randn(labels, dimension) / dimension**0.5)
        self.label_region_bias = nn.Parameter(torch.zeros(labels, region_count))
        # Zero init: cell logits start at the inherited region-token encoder bias, so the fused model starts at the
        # region-token encoder baseline.
        self.cell_weight = nn.Parameter(torch.zeros(labels, 8, dimension))
        self.cell_bias = nn.Parameter(self.base.head[2].bias.detach().clone())
        self.fusion_logit = nn.Parameter(torch.full((labels,), fusion_logit_init))
        # Voxel grid of the feature map, built on first use; a constant, so not part of the state dict.
        self.register_buffer("coordinates", torch.zeros(3, 1), persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    def _coordinates(self, shape: torch.Size, device: torch.device) -> torch.Tensor:
        depth, height, width = shape
        if self.coordinates.shape[-1] != depth * height * width:
            grid = torch.meshgrid(
                torch.arange(depth, device=device, dtype=torch.float32),
                torch.arange(height, device=device, dtype=torch.float32),
                torch.arange(width, device=device, dtype=torch.float32),
                indexing="ij",
            )
            self.coordinates = torch.stack([axis.reshape(-1) for axis in grid])
        return self.coordinates

    def _cells(self, features: torch.Tensor, masks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coordinates = self._coordinates(features.shape[2:], features.device)
        tokens = octant_tokens(features, masks, coordinates)
        logits = torch.einsum("brkc,lkc->brl", tokens, self.cell_weight) / 8
        return logits + self.cell_bias, tokens.mean(2)

    def _vote(self, cells: torch.Tensor, descriptor: torch.Tensor,
              available: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = functional.normalize(self.token_norm(descriptor), dim=-1)
        queries = functional.normalize(self.label_queries, dim=-1)
        attention_logits = torch.einsum("brd,ld->blr", normalized, queries) / 0.1
        attention_logits = attention_logits + self.label_region_bias.unsqueeze(0)
        attention_logits = attention_logits.masked_fill(available.unsqueeze(1) <= 0, -1e4)
        if 0 < self.top_k < attention_logits.shape[-1]:
            threshold = attention_logits.topk(self.top_k, dim=-1).values[..., -1:]
            attention_logits = attention_logits.masked_fill(attention_logits < threshold, -1e4)
        attention = torch.softmax(attention_logits, dim=-1)
        # A weighted vote of per-anatomy logits, so supervised cells and region output share a scale.
        return torch.einsum("blr,brl->bl", attention, cells), attention

    def forward(self, value: torch.Tensor, masks: torch.Tensor, available: torch.Tensor,
                wrong_masks: torch.Tensor | None = None, wrong_available: torch.Tensor | None = None) -> dict:
        """`main` = region-token encoder global logits + gated region vote. With another patient's masks (the
        counterfactual used in
        training and model selection) it also returns `main_wrong_mask` and `region_wrong_mask`."""
        with torch.no_grad():
            stages = self.base.encoder(value)
            global_logits = self.base.head(stages[4].mean((2, 3, 4)))
            region_features = stages[self.encoder_stage]
        cells, descriptor = self._cells(region_features, masks)
        region, attention = self._vote(cells, descriptor, available)
        region = region * available.any(dim=-1, keepdim=True)
        gate = torch.sigmoid(self.fusion_logit).unsqueeze(0)
        output = {"main": global_logits + gate * region, "region": region, "cells": cells, "attention": attention}
        if wrong_masks is not None:
            wrong_cells, wrong_descriptor = self._cells(region_features, wrong_masks)
            wrong_region, _ = self._vote(wrong_cells, wrong_descriptor, wrong_available)
            wrong_region = wrong_region * wrong_available.any(dim=-1, keepdim=True)
            output["main_wrong_mask"] = global_logits + gate * wrong_region
            output["region_wrong_mask"] = wrong_region
        return output
