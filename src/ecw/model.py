"""BioGPT writer conditioned by a prefix of embeddings (BioGPT has no cross-attention).

Prefix = 25 evidence-slot tokens + the image tokens mean-pooled 864 -> 288, projected to
BioGPT's width by `to_prefix`, prepended to the text embeddings. Position budget (BioGPT has
1024 learned positions, position id = running count of attended tokens): 313 + text <= 1024.
Greedy decoding uses the HF DynamicCache.

Arms (`src.ecw.data`) keep the prefix shape and zero the attention mask over the switched-off family
(evidence slots / image tokens), so masked tokens neither are attended nor take a position id. The reported arm
`evidence` masks the image tokens: BioGPT reads the 25 evidence tokens and the verbalised evidence only. `image`
reads the 288 image tokens only.

Fewer than 288 image tokens are used unpooled. With `volume_encoder` (module ablation, EDM off, ECW on) the writer
reads the cached volume through its own vanilla 3D ViT encoder (`src.ablation.vanilla`, 216 tokens of width 512),
trained with the writer as a newly initialised part.
`parameter_groups` splits the pretrained BioGPT weights from the newly initialised ones (conditioner, to_prefix), which
train at their own learning rates (`src.ecw.train`). `build_writer` returns this writer or, for `decoder="vanilla"`
(module ablation, ECW off), the vanilla encoder-decoder of `src.ablation.vanilla`.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from src.ecw.data import REPORTED_ARM, arm_flags
from src.ecw.fusion import EvidenceFusion
from src.ecw.projector import EvidenceTokenProjector

BIOGPT_ID = "microsoft/biogpt"
BIOGPT_REVISION = "eb0d815e95434dc9e3b78f464e52b899bee7d923"  # the snapshot the writers were trained from
CONDITIONER_WIDTH = 512
DROPOUT = 0.1
VISUAL_TOKENS = 288          # pooled image tokens (864 / 3, non-overlapping mean)
PREFIX_SLOTS = 192           # BPE slots of the verbalised evidence prefix (18 findings, mined findings, exemplar)
MAX_REPORT_TOKENS = 711      # 313 + 711 = 1024 positions
MAX_NEW_TOKENS = 517         # 313 + 192 + 2 + 517 = 1024
DECODERS = ("biogpt", "vanilla")   # vanilla: the module ablation's encoder-decoder (src.ablation.vanilla)


class EvidenceConditioner(nn.Module):
    """Evidence projector + fusion with image tokens -> memory (B, slots + visual, 512)."""

    def __init__(self, index, visual_dim: int) -> None:
        super().__init__()
        self.projector = EvidenceTokenProjector(index.num_slots, CONDITIONER_WIDTH, DROPOUT)
        self.fusion = EvidenceFusion([slot.anatomy for slot in index.slots], visual_dim,
                                     CONDITIONER_WIDTH, DROPOUT)
        self.register_buffer("evidence_family", index.family_ids.clone())
        self.register_buffer("evidence_slot", index.slot_ids.clone())

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        tokens = self.projector(batch["evidence_value"], batch["evidence_state"],
                                batch["evidence_mask"], self.evidence_family, self.evidence_slot)
        return self.fusion(tokens, batch["a_vis_seq"])


def prefix_attention(batch: Dict[str, torch.Tensor], num_slots: int, num_visual: int, evidence_on: bool,
                     visual_on: bool) -> torch.Tensor:
    """(B, slots + visual) bool: which prefix tokens the writer attends to."""
    reference = batch["a_vis_seq"]
    attend = torch.ones((reference.shape[0], num_slots + num_visual), dtype=torch.bool, device=reference.device)
    attend[:, :num_slots] = evidence_on
    attend[:, num_slots:] = visual_on
    return attend


class BioGPTWriter(nn.Module):
    def __init__(self, index, visual_dim: int, visual_tokens: int, biogpt: str = BIOGPT_ID,
                 pretrained: bool = True, arm: str = REPORTED_ARM, volume_encoder: bool | str = False) -> None:
        super().__init__()
        self.decoder, self.arm, self.text_offset = "biogpt", arm, 0
        self.evidence_on, self.visual_on = arm_flags(arm)
        from transformers import AutoConfig, AutoModelForCausalLM

        self.encoder = None
        if volume_encoder == "resnet":     # the module ablation's 3D ResNet-18 (src.ablation.v1base), one token
            from src.ablation.v1base import WIDTH, VolumeEncoder
            self.encoder = VolumeEncoder()
            visual_dim, visual_tokens = WIDTH, 1
        elif volume_encoder:
            from src.ablation.vanilla import TOKENS, WIDTH, VanillaEncoder3D
            self.encoder = VanillaEncoder3D()
            visual_dim, visual_tokens = WIDTH, TOKENS

        self.visual_pool = min(visual_tokens, VISUAL_TOKENS)
        if visual_tokens % self.visual_pool:
            raise ValueError(f"{visual_tokens} image tokens cannot be pooled to {VISUAL_TOKENS} "
                             f"non-overlapping groups")
        self.conditioner = EvidenceConditioner(index, visual_dim)
        config = AutoConfig.from_pretrained(biogpt, revision=BIOGPT_REVISION)
        # Decoding overwrites every weight from the checkpoint, so it skips the weight load.
        self.lm = (AutoModelForCausalLM.from_pretrained(biogpt, revision=BIOGPT_REVISION)
                   if pretrained else AutoModelForCausalLM.from_config(config))
        hidden = config.hidden_size
        self.to_prefix = nn.Sequential(nn.Linear(CONDITIONER_WIDTH, hidden), nn.GELU(),
                                       nn.LayerNorm(hidden), nn.Dropout(DROPOUT))
        self.pad_id = config.pad_token_id or 1
        self.max_positions = int(config.max_position_embeddings)
        self.num_slots = index.num_slots
        self.n_prefix = index.num_slots + self.visual_pool

    def parameter_groups(self, pretrained_lr: float, new_lr: float) -> list:
        """Optimizer groups: the pretrained BioGPT weights at `pretrained_lr`; every newly initialised weight
        (conditioner, to_prefix) at `new_lr`."""
        pretrained = list(self.lm.parameters())
        seen = {id(p) for p in pretrained}
        new = [p for p in self.parameters() if id(p) not in seen]
        return [{"params": new, "lr": new_lr, "name": "new"},
                {"params": pretrained, "lr": pretrained_lr, "name": "pretrained"}]

    def check_position_budget(self, max_text_tokens: int, max_new_tokens: int) -> None:
        training = self.n_prefix + max_text_tokens
        decoding = self.n_prefix + PREFIX_SLOTS + 2 + max_new_tokens
        if max(training, decoding) > self.max_positions:
            raise ValueError(f"BioGPT position budget exceeded: training {training}, decoding "
                             f"{decoding}, limit {self.max_positions}")

    def _prefix(self, batch: Dict[str, torch.Tensor]):
        """(prefix embeddings (B, n_prefix, d), attention mask (B, n_prefix))."""
        if self.encoder is not None:
            batch = {**batch, "a_vis_seq": self.encoder(batch["a_vis_seq"])}
        memory = self.conditioner(batch)
        evidence, visual = memory[:, :self.num_slots], memory[:, self.num_slots:]
        visual = torch.nn.functional.adaptive_avg_pool1d(visual.transpose(1, 2), self.visual_pool)
        prefix = self.to_prefix(torch.cat([evidence, visual.transpose(1, 2)], dim=1))
        attend = prefix_attention(batch, self.num_slots, self.visual_pool, self.evidence_on, self.visual_on)
        return prefix, attend.long()

    def _hidden(self, embeds, attend, **kwargs):
        return self.lm.biogpt(inputs_embeds=embeds, attention_mask=attend, **kwargs)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Logits over the text positions only (the prefix is dropped before the vocabulary projection)."""
        input_ids = batch["input_ids"]
        prefix, prefix_attend = self._prefix(batch)
        text = self.lm.get_input_embeddings()(input_ids)
        embeds = torch.cat([prefix.to(text.dtype), text], dim=1)
        attend = torch.cat([prefix_attend, (input_ids != self.pad_id).long()], dim=1)
        hidden = self._hidden(embeds, attend, use_cache=False)[0]
        return self.lm.output_projection(hidden[:, prefix.shape[1]:])

    @torch.no_grad()
    def generate(self, batch: Dict[str, torch.Tensor], eos_id: int, max_new_tokens: int,
                 seed: torch.Tensor, num_beams: int = 1, length_penalty: float = 1.0) -> torch.Tensor:
        """Decode from `seed` (BOS + prefix + SEP); returns seed + generated ids per row. Greedy by default; with
        num_beams > 1, beam search with length normalisation `length_penalty` (decoding choice on dev; HF generate)."""
        prefix, prefix_attend = self._prefix(batch)
        tokens = seed
        embed = self.lm.get_input_embeddings()
        finished = torch.zeros(tokens.shape[0], dtype=torch.bool, device=tokens.device)
        steps = max(0, min(max_new_tokens, self.max_positions - prefix.shape[1] - tokens.shape[1]))
        if steps == 0:
            return tokens
        text = embed(tokens)
        attend = torch.cat([prefix_attend, (tokens != self.pad_id).long()], dim=1)
        if num_beams > 1:
            new = self.lm.generate(inputs_embeds=torch.cat([prefix.to(text.dtype), text], dim=1), attention_mask=attend,
                                   max_new_tokens=steps, num_beams=num_beams, length_penalty=length_penalty,
                                   early_stopping=True, do_sample=False, eos_token_id=eos_id, pad_token_id=self.pad_id)
            return torch.cat([tokens, new.to(tokens.device)], dim=1)
        out = self._hidden(torch.cat([prefix.to(text.dtype), text], dim=1), attend, use_cache=True)
        cache = out.past_key_values
        logits = self.lm.output_projection(out[0][:, -1])
        for step in range(steps):
            nxt = logits.float().argmax(dim=-1)
            nxt = torch.where(finished, torch.full_like(nxt, self.pad_id), nxt)
            tokens = torch.cat([tokens, nxt.unsqueeze(1)], dim=1)
            finished |= nxt == eos_id
            if bool(finished.all()) or step == steps - 1:
                break
            attend = torch.cat([attend, (nxt != self.pad_id).long().unsqueeze(1)], dim=1)
            out = self._hidden(embed(nxt.unsqueeze(1)), attend, past_key_values=cache, use_cache=True)
            logits = self.lm.output_projection(out[0][:, -1])
        return tokens


def build_writer(decoder: str, index, visual_dim: int, visual_tokens: int, biogpt: str = BIOGPT_ID,
                 pretrained: bool = True, arm: str = REPORTED_ARM, volume_encoder: bool | str = False) -> nn.Module:
    """The BioGPT writer (with `volume_encoder`: reading the volume through its own vanilla 3D ViT encoder, or with
    "resnet" through the 3D ResNet-18 of `src.ablation.v1base`), or the
    vanilla encoder-decoder of the module ablation (same vocabulary and text layout)."""
    if decoder not in DECODERS:
        raise ValueError(f"unknown decoder {decoder!r}; expected one of {DECODERS}")
    if decoder == "biogpt":
        return BioGPTWriter(index, visual_dim, visual_tokens, biogpt, pretrained=pretrained, arm=arm,
                            volume_encoder=volume_encoder)
    from transformers import AutoConfig
    from src.ablation.vanilla import VanillaWriter
    config = AutoConfig.from_pretrained(biogpt, revision=BIOGPT_REVISION)
    return VanillaWriter(index, arm, config.vocab_size, config.pad_token_id or 1, PREFIX_SLOTS + 2)
