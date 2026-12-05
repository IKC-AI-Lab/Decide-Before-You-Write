"""Vanilla encoder-decoder of the module ablation: the base (EDM off, ECW off), and its frozen encoder's tokens.

Encoder (EDM off): a vanilla 3D ViT (Dosovitskiy et al., ICLR 2021). Conv3d patch embedding (32x32x16 patches of the
cached 192x192x96 volume -> 216 tokens) with LayerNorm, fixed sinusoidal positions, 3 pre-norm Transformer encoder
layers and a final LayerNorm. Decoder (ECW off): a vanilla 3-layer Transformer decoder with cross-attention, sinusoidal
positions and tied input/output embeddings over the BioGPT BPE vocabulary (the vocabulary of every writer, so outputs
are compared token for token), post-norm layers (Vaswani et al., 2017). Both use the base sizes of R2Gen (Chen et al.,
EMNLP 2020): width 512, 8 heads, feed-forward 512, dropout 0.1. Everything is
trained from scratch on the report token loss (`src.ecw.train --decoder vanilla`, the recipe of every writer).

EDM on (`--arm evidence`): EDM replaces the encoder. The decoder's memory is EDM's output: the 25 evidence-slot tokens
(the evidence projector of `src.ecw`) followed by the verbalised evidence tokens (the text prefix of `src.ecw.data`).
ECW on replaces this decoder with the BioGPT writer (`src.ecw.model`); with EDM off the writer reads the volume
through its own copy of this encoder, trained with it from scratch (`src.ecw.train --from-volume`). ECC's decisions
for the rows without EDM come from a linear probe (`src.ablation.vanilla_head`) on the frozen encoder of row 1, whose
tokens are written by:

    python -m src.ablation.vanilla extract --checkpoint <edm0_ecw0 seed42 model.pt> --out <dir>
        -> <dir>/<split>/<volume>.nii.gz.pt {"a_vis_seq": (216, 512) fp16} + manifest.json, split = train, dev, valid
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.ecw.data import arm_flags
from src.ecw.projector import EvidenceTokenProjector

WIDTH, HEADS, FEEDFORWARD, LAYERS, DROPOUT = 512, 8, 512, 3, 0.1
PATCH = (32, 32, 16)
TOKENS = (192 // PATCH[0]) * (192 // PATCH[1]) * (96 // PATCH[2])   # 216
MAX_POSITIONS = 1024


def sinusoid(length: int, width: int, device=None) -> torch.Tensor:
    """(length, width) fixed sinusoidal positions (Vaswani et al., 2017)."""
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    rate = torch.exp(torch.arange(0, width, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / width))
    table = torch.zeros(length, width, device=device)
    table[:, 0::2] = torch.sin(position * rate)
    table[:, 1::2] = torch.cos(position * rate)
    return table


class VanillaEncoder3D(nn.Module):
    """(B, 192, 192, 96) volume -> (B, 216, 512) tokens."""

    def __init__(self) -> None:
        super().__init__()
        self.patch = nn.Conv3d(1, WIDTH, kernel_size=PATCH, stride=PATCH)
        self.patch_norm = nn.LayerNorm(WIDTH)
        self.dropout = nn.Dropout(DROPOUT)
        layer = nn.TransformerEncoderLayer(WIDTH, HEADS, FEEDFORWARD, DROPOUT, batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, LAYERS, norm=nn.LayerNorm(WIDTH), enable_nested_tensor=False)

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_norm(self.patch(volume.unsqueeze(1).float()).flatten(2).transpose(1, 2))
        tokens = tokens + sinusoid(tokens.shape[1], WIDTH, tokens.device).to(tokens.dtype)
        return self.layers(self.dropout(tokens))


class VanillaWriter(nn.Module):
    """The base writer; the same call interface as `src.ecw.model.BioGPTWriter` (forward, generate, parameter_groups).

    Its logits cover the report positions only: `text_offset` (= prefix length - 1) is the first label position."""

    def __init__(self, index, arm: str, vocab_size: int, pad_id: int, prefix_length: int) -> None:
        super().__init__()
        self.decoder, self.arm = "vanilla", arm
        self.evidence_on, _ = arm_flags(arm)
        self.pad_id, self.prefix_length = pad_id, prefix_length
        self.text_offset = prefix_length - 1
        self.num_slots = index.num_slots
        self.embed = nn.Embedding(vocab_size, WIDTH, padding_idx=pad_id)
        nn.init.normal_(self.embed.weight, mean=0.0, std=WIDTH ** -0.5)
        with torch.no_grad():
            self.embed.weight[pad_id].zero_()
        if self.evidence_on:
            self.evidence = EvidenceTokenProjector(index.num_slots, WIDTH, DROPOUT)
            self.register_buffer("evidence_family", index.family_ids.clone())
            self.register_buffer("evidence_slot", index.slot_ids.clone())
        else:
            self.encoder = VanillaEncoder3D()
        self.dropout = nn.Dropout(DROPOUT)
        layer = nn.TransformerDecoderLayer(WIDTH, HEADS, FEEDFORWARD, DROPOUT, batch_first=True)
        self.layers = nn.TransformerDecoder(layer, LAYERS)

    def parameter_groups(self, pretrained_lr: float, new_lr: float) -> list:
        """Every weight is newly initialised."""
        return [{"params": list(self.parameters()), "lr": new_lr, "name": "new"}]

    def check_position_budget(self, max_text_tokens: int, max_new_tokens: int) -> None:
        if max(max_text_tokens, max_new_tokens + 1, self.prefix_length) > MAX_POSITIONS:
            raise ValueError(f"vanilla decoder position budget exceeded (limit {MAX_POSITIONS})")

    def _text(self, ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embed(ids) * math.sqrt(WIDTH)
        return self.dropout(embedded + sinusoid(ids.shape[1], WIDTH, ids.device).to(embedded.dtype))

    def memory(self, batch: Dict[str, torch.Tensor]):
        """(memory (B, M, 512), key padding mask (B, M) or None): EDM's output when EDM is on, else the encoder's."""
        if not self.evidence_on:
            return self.encoder(batch["a_vis_seq"]), None
        slots = self.evidence(batch["evidence_value"], batch["evidence_state"], batch["evidence_mask"],
                              self.evidence_family, self.evidence_slot)
        source = batch["input_ids"][:, 1:self.prefix_length - 1]          # the verbalised evidence (BOS, SEP cut)
        text = self._text(source)
        memory = torch.cat([slots.to(text.dtype), text], dim=1)
        padding = torch.cat([torch.zeros(slots.shape[:2], dtype=torch.bool, device=source.device),
                             source == self.pad_id], dim=1)
        return memory, padding

    def _logits(self, target: torch.Tensor, memory: torch.Tensor, padding: Optional[torch.Tensor]) -> torch.Tensor:
        length = target.shape[1]
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool, device=target.device), diagonal=1)
        hidden = self.layers(self._text(target), memory, tgt_mask=causal,
                             tgt_key_padding_mask=target == self.pad_id, memory_key_padding_mask=padding)
        return F.linear(hidden, self.embed.weight)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Logits of the label positions text_offset.. (the decoder starts from the separator)."""
        memory, padding = self.memory(batch)
        return self._logits(batch["input_ids"][:, self.text_offset:], memory, padding)

    @torch.no_grad()
    def generate(self, batch: Dict[str, torch.Tensor], eos_id: int, max_new_tokens: int,
                 seed: torch.Tensor, num_beams: int = 1, length_penalty: float = 1.0) -> torch.Tensor:
        """seed (BOS + prefix + SEP) + generated ids per row; greedy, or beam search with the score divided by
        (generated length ** length_penalty), stopping once `num_beams` hypotheses have ended."""
        memory, padding = self.memory(batch)
        start = seed[:, self.text_offset:]
        steps = max(0, min(max_new_tokens, MAX_POSITIONS - start.shape[1]))
        if num_beams > 1:
            new = self._beam(start, memory, padding, eos_id, steps, num_beams, length_penalty)
            return torch.cat([seed, new], dim=1)
        tokens = start
        finished = torch.zeros(start.shape[0], dtype=torch.bool, device=start.device)
        for _ in range(steps):
            nxt = self._logits(tokens, memory, padding)[:, -1].float().argmax(dim=-1)
            nxt = torch.where(finished, torch.full_like(nxt, self.pad_id), nxt)
            tokens = torch.cat([tokens, nxt.unsqueeze(1)], dim=1)
            finished |= nxt == eos_id
            if bool(finished.all()):
                break
        return torch.cat([seed, tokens[:, start.shape[1]:]], dim=1)

    def _beam(self, start, memory, padding, eos_id, steps, beams, length_penalty) -> torch.Tensor:
        batch = start.shape[0]
        memory = memory.repeat_interleave(beams, 0)
        padding = padding.repeat_interleave(beams, 0) if padding is not None else None
        tokens = start.repeat_interleave(beams, 0)
        scores = torch.zeros(batch, beams, device=start.device)
        scores[:, 1:] = float("-inf")
        ended = [[] for _ in range(batch)]                      # (normalised score, generated ids)
        done = [False] * batch
        for step in range(steps):
            logprobs = F.log_softmax(self._logits(tokens, memory, padding)[:, -1].float(), dim=-1)
            vocab = logprobs.shape[-1]
            total = (scores.view(-1, 1) + logprobs).view(batch, beams * vocab)
            top, where = total.topk(2 * beams, dim=1)
            keep_rows, keep_tokens, keep_scores = [], [], []
            for b in range(batch):
                chosen = []
                for score, flat in zip(top[b].tolist(), where[b].tolist()):
                    beam, token = divmod(flat, vocab)
                    row = b * beams + beam
                    if done[b]:
                        chosen.append((row, self.pad_id, float("-inf")))
                    elif token == eos_id:
                        generated = tokens[row, start.shape[1]:].tolist() + [eos_id]
                        ended[b].append((score / (len(generated) ** length_penalty), generated))
                        ended[b] = sorted(ended[b], key=lambda h: -h[0])[:beams]
                        continue
                    else:
                        chosen.append((row, token, score))
                    if len(chosen) == beams:
                        break
                while len(chosen) < beams:
                    chosen.append((b * beams, self.pad_id, float("-inf")))
                if len(ended[b]) >= beams:
                    done[b] = True
                for row, token, score in chosen:
                    keep_rows.append(row)
                    keep_tokens.append(token)
                    keep_scores.append(score)
            index = torch.tensor(keep_rows, device=tokens.device)
            tokens = torch.cat([tokens[index], torch.tensor(keep_tokens, device=tokens.device).unsqueeze(1)], dim=1)
            scores = torch.tensor(keep_scores, device=tokens.device).view(batch, beams)
            if all(done):
                break
        out = []
        for b in range(batch):
            hypotheses = list(ended[b])
            if not hypotheses:            # nothing ended within the budget: the best open beam
                for k in range(beams):
                    generated = tokens[b * beams + k, start.shape[1]:].tolist()
                    hypotheses.append((float(scores[b, k]) / max(len(generated), 1) ** length_penalty, generated))
            out.append(max(hypotheses, key=lambda h: h[0])[1])
        longest = max(len(ids) for ids in out)
        padded = torch.full((batch, longest), self.pad_id, dtype=torch.long, device=start.device)
        for b, ids in enumerate(out):
            padded[b, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=start.device)
        return padded


def load_encoder(checkpoint: Path) -> VanillaEncoder3D:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("decoder") != "vanilla" or payload.get("arm") != "image":
        raise SystemExit(f"{checkpoint} is not a vanilla image-arm writer")
    encoder = VanillaEncoder3D()
    encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in payload["model"].items()
                             if k.startswith("encoder.")})
    return encoder.eval()


def extract(checkpoint: Path, out: Path, batch_size: int = 16) -> None:
    from src.common import paths
    from src.ablation.vanilla_head import split_volumes
    from src.common.runtime import sha256_file
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = load_encoder(checkpoint).to(device)
    for split in ("train", "dev", "valid"):
        target = out / split
        if (target / "manifest.json").is_file():
            print(f"skip {split}: {target}/manifest.json exists", flush=True)
            continue
        target.mkdir(parents=True, exist_ok=True)
        volumes = split_volumes(split)
        for start in range(0, len(volumes), batch_size):
            names = volumes[start:start + batch_size]
            batch = torch.from_numpy(np.stack([np.load(paths.VOLUME_CACHE / f"{v}.npy") for v in names])).to(device)
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
                tokens = encoder(batch)
            for name, row in zip(names, tokens):
                torch.save({"a_vis_seq": row.to(torch.float16).cpu()}, target / f"{name}.nii.gz.pt")
        (target / "manifest.json").write_text(json.dumps({
            "split": split, "volumes": len(volumes), "tokens": list(tokens.shape[1:]),
            "producer": "vanilla 3D ViT encoder (src.ablation.vanilla)", "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint)}, indent=1) + "\n")
        print(f"{split}: {len(volumes)} volumes -> {target}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract", help="frozen encoder tokens for train, dev and valid")
    e.add_argument("--checkpoint", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    extract(args.checkpoint, args.out)


if __name__ == "__main__":
    main()
