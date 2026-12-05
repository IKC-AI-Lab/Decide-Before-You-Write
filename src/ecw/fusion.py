"""Evidence tokens + projected visual tokens -> one memory sequence (evidence block first).

Each token gets a type embedding (global evidence / regional evidence / visual) and a region
embedding (id 0 = whole volume, anatomies numbered from 1).
"""
from __future__ import annotations

from typing import Optional, Sequence

import torch
from torch import nn

TYPE_EVIDENCE_GLOBAL, TYPE_EVIDENCE_REGION, TYPE_VISUAL = 0, 1, 2
NUM_TYPES = 3
REGION_WHOLE_VOLUME = 0


class EvidenceFusion(nn.Module):
    def __init__(self, slot_anatomies: Sequence[Optional[str]], visual_dim: int,
                 d_model: int, dropout: float) -> None:
        super().__init__()
        anatomies = sorted({a for a in slot_anatomies if a is not None})
        anatomy_id = {name: position + 1 for position, name in enumerate(anatomies)}
        self.register_buffer("slot_region_ids", torch.tensor(
            [REGION_WHOLE_VOLUME if a is None else anatomy_id[a] for a in slot_anatomies],
            dtype=torch.long))
        self.register_buffer("slot_type_ids", torch.tensor(
            [TYPE_EVIDENCE_GLOBAL if a is None else TYPE_EVIDENCE_REGION for a in slot_anatomies],
            dtype=torch.long))
        self.visual_projection = nn.Sequential(
            nn.Linear(visual_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
        self.type_embedding = nn.Embedding(NUM_TYPES, d_model)
        self.region_embedding = nn.Embedding(len(anatomies) + 1, d_model)
        self.memory_norm = nn.LayerNorm(d_model)
        nn.init.normal_(self.type_embedding.weight, std=0.02)
        nn.init.normal_(self.region_embedding.weight, std=0.02)

    def forward(self, evidence_tokens: torch.Tensor, visual_features: torch.Tensor) -> torch.Tensor:
        """(B,S,d) + (B,V,visual_dim) -> (B,S+V,d)."""
        evidence = evidence_tokens + (self.type_embedding(self.slot_type_ids)
                                      + self.region_embedding(self.slot_region_ids)).unsqueeze(0)
        visual = self.visual_projection(visual_features) + (
            self.type_embedding.weight[TYPE_VISUAL]
            + self.region_embedding.weight[REGION_WHOLE_VOLUME]).view(1, 1, -1)
        return self.memory_norm(torch.cat([evidence, visual], dim=1))
