"""Base encoder-decoder of the module ablation (EDM off, ECW off): a 3D ResNet-18 and a word-level Transformer decoder.

Encoder (EDM off): a 3D ResNet-18 trained from scratch (7x7x7 stride-2 stem with max pooling, four stages of two
basic blocks, 64-128-256-512 channels, global average pooling) on the cached 192x192x96 volume read as
(1, 96, 192, 192) with intensities in [0, 1]; its 512-d global vector goes through Linear, LayerNorm, GELU and dropout
and is the decoder's single memory token. Decoder (ECW off): a 4-layer pre-norm Transformer decoder (width 512, 8 heads,
feed-forward 2048, dropout 0.1, learned positions, tied output projection) over a word-level vocabulary built on the
train reports: lowercased text split into [a-z0-9]+ runs and single punctuation marks, tokens seen at least twice,
<pad> <bos> <eos> <unk>; reports are cut to 160 tokens with BOS and EOS. Decoding is greedy, and the report is the
decoded word sequence joined by spaces with the space before . , ; : ! ? and inside brackets removed, used as it is.
Training: AdamW (lr 2e-4, weight decay 0.01, betas 0.9 / 0.999), cosine decay to 1e-6 after a one-epoch linear
warmup, 20 epochs, batches of 16 with two batches per optimizer step, bf16 autocast, gradient clipping at 1.0, cross
entropy over the report tokens; the weights of the epoch with the highest BLEU-4 of the greedy dev reports are kept
(per-sample smoothed BLEU, as in the scored metric).

EDM on (`--arm evidence`): EDM replaces the encoder. The decoder's memory is EDM's output: the 25 evidence-slot tokens
(the evidence projector of `src.ecw`) followed by the verbalised evidence (`src.ecw.data.verbalise`) in the same
word vocabulary (built on the train reports and the train verbalised evidence), at most 192 words, embedded by the
decoder's token embedding with sinusoidal positions. ECW on with EDM off: the BioGPT writer reads the volume through
this encoder, trained with it from scratch (`src.ecw.train --from-volume --volume-encoder resnet`).

    python -m src.ablation.v1base train --arm image|evidence --seed S --output <model.pt>
    python -m src.ablation.v1base decode --checkpoint <model.pt> --split valid|dev --name <decode name>
        [--decisions-root <records root>]  -> WRITER/decodes/<name>/generations.json (as src.ecw.decode writes it)
    python -m src.ablation.v1base extract --checkpoint <image-arm model.pt> --out <dir>
        -> <dir>/<split>/<volume>.nii.gz.pt {"a_vis_seq": (1, 512) fp16} + manifest.json, split = train, dev, valid
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.ecw.data import arm_flags
from src.ecw.projector import EvidenceTokenProjector

WIDTH, HEADS, LAYERS, FEEDFORWARD, DROPOUT = 512, 8, 4, 2048, 0.1
MAX_REPORT_TOKENS = 160          # BOS + report words + EOS
MAX_POSITIONS = 192
PREFIX_WORDS = 192               # verbalised evidence (EDM on)
MIN_FREQ, MAX_VOCAB = 2, 30000
EPOCHS, LR, MIN_LR, WEIGHT_DECAY, BETAS, CLIP = 20, 2e-4, 1e-6, 0.01, (0.9, 0.999), 1.0
BATCH, ACCUMULATE = 16, 2


class WordTokenizer:
    """Word-level vocabulary with the writer tokenizer's interface (`src.ecw.data.WriterDataset`, `collate`).

    Sequence: prefix words PAD-filled to `prefix_slots` + [BOS] + report words + [EOS]; `prefix_length` covers the
    prefix and BOS, so the decoder input starts at BOS."""
    PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
    cased = True                 # the output is used as decoded (no recase)

    def __init__(self, itos: Sequence[str], prefix_slots: int, max_tokens: int = MAX_REPORT_TOKENS) -> None:
        self.itos = list(itos)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = (self.stoi[t] for t in (self.PAD, self.BOS, self.EOS, self.UNK))
        self.sep_id = self.bos_id
        self.prefix_slots, self.max_tokens = prefix_slots, max_tokens
        self.prefix_length = prefix_slots + 1

    @staticmethod
    def words(text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+|[^\w\s]", re.sub(r"\s+", " ", str(text).lower().strip()))

    @classmethod
    def build(cls, texts: Iterable[str], prefix_slots: int) -> "WordTokenizer":
        counts = Counter()
        for text in texts:
            counts.update(cls.words(text))
        itos = [cls.PAD, cls.BOS, cls.EOS, cls.UNK]
        for token, count in counts.most_common():
            if count < MIN_FREQ or len(itos) >= MAX_VOCAB:
                break
            if token not in itos:
                itos.append(token)
        return cls(itos, prefix_slots)

    def __len__(self) -> int:
        return len(self.itos)

    def _ids(self, text: str) -> List[int]:
        return [self.stoi.get(w, self.unk_id) for w in self.words(text)]

    def prefix_tokens_needed(self, prefix: str) -> int:
        return len(self._ids(prefix))

    def encode(self, text: str, prefix: str) -> List[int]:
        slots = self._ids(prefix)[: self.prefix_slots] if prefix else []
        slots += [self.pad_id] * (self.prefix_slots - len(slots))
        return slots + [self.bos_id] + self._ids(text)[: self.max_tokens - 2] + [self.eos_id]

    def decode(self, ids: Sequence[int]) -> str:
        """The report after the prefix and BOS, up to the first EOS."""
        words = []
        for i in [int(i) for i in ids][self.prefix_length:]:
            if i == self.eos_id:
                break
            if i not in (self.pad_id, self.bos_id, self.unk_id):
                words.append(self.itos[i])
        text = re.sub(r"\s+([.,;:!?])", r"\1", " ".join(words))
        return re.sub(r"\s+\)", ")", re.sub(r"\(\s+", "(", text)).strip()


class BasicBlock3D(nn.Module):
    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(inplanes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.downsample(x) if self.downsample is not None else x
        out = self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))
        return self.relu(out + identity)


class ResNet3D18(nn.Module):
    """(B, 1, D, H, W) -> (B, 512) global vector."""

    def __init__(self) -> None:
        super().__init__()
        self.inplanes = 64
        self.stem = nn.Sequential(nn.Conv3d(1, 64, 7, 2, 3, bias=False), nn.BatchNorm3d(64), nn.ReLU(inplace=True),
                                  nn.MaxPool3d(3, 2, 1))
        self.layer1, self.layer2 = self._stage(64, 1), self._stage(128, 2)
        self.layer3, self.layer4 = self._stage(256, 2), self._stage(512, 2)
        self.pool = nn.AdaptiveAvgPool3d(1)
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def _stage(self, planes: int, stride: int) -> nn.Sequential:
        down = None
        if stride != 1 or self.inplanes != planes:
            down = nn.Sequential(nn.Conv3d(self.inplanes, planes, 1, stride, bias=False), nn.BatchNorm3d(planes))
        blocks = [BasicBlock3D(self.inplanes, planes, stride, down), BasicBlock3D(planes, planes)]
        self.inplanes = planes
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        return self.pool(x).flatten(1)


class VolumeEncoder(nn.Module):
    """Cached (B, 192, 192, 96) volume in [-1, 1] -> (B, 1, 512): the ResNet's projected global vector."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = ResNet3D18()
        self.project = nn.Sequential(nn.Linear(512, WIDTH), nn.LayerNorm(WIDTH), nn.GELU(), nn.Dropout(DROPOUT))

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        x = ((volume.float() + 1.0) / 2.0).permute(0, 3, 1, 2).unsqueeze(1)
        return self.project(self.backbone(x)).unsqueeze(1)


def sinusoid(length: int, width: int, device=None) -> torch.Tensor:
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    rate = torch.exp(torch.arange(0, width, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / width))
    table = torch.zeros(length, width, device=device)
    table[:, 0::2] = torch.sin(position * rate)
    table[:, 1::2] = torch.cos(position * rate)
    return table


class BaseWriter(nn.Module):
    """The base writer; the call interface of `src.ecw.model.BioGPTWriter` (forward, generate)."""

    def __init__(self, index, arm: str, vocab_size: int, pad_id: int, prefix_length: int) -> None:
        super().__init__()
        self.decoder, self.arm = "v1base", arm
        self.evidence_on, _ = arm_flags(arm)
        self.pad_id, self.prefix_length = pad_id, prefix_length
        self.text_offset = prefix_length - 1
        self.token_embed = nn.Embedding(vocab_size, WIDTH, padding_idx=pad_id)
        self.position_embed = nn.Embedding(MAX_POSITIONS, WIDTH)
        layer = nn.TransformerDecoderLayer(WIDTH, HEADS, FEEDFORWARD, DROPOUT, batch_first=True, norm_first=True)
        self.layers = nn.TransformerDecoder(layer, LAYERS)
        self.out_norm = nn.LayerNorm(WIDTH)
        self.lm_head = nn.Linear(WIDTH, vocab_size, bias=False)
        self.lm_head.weight = self.token_embed.weight
        if self.evidence_on:
            self.evidence = EvidenceTokenProjector(index.num_slots, WIDTH, DROPOUT)
            self.register_buffer("evidence_family", index.family_ids.clone())
            self.register_buffer("evidence_slot", index.slot_ids.clone())
        else:
            self.encoder = VolumeEncoder()

    def memory(self, batch: Dict[str, torch.Tensor]):
        if not self.evidence_on:
            return self.encoder(batch["a_vis_seq"]), None
        slots = self.evidence(batch["evidence_value"], batch["evidence_state"], batch["evidence_mask"],
                              self.evidence_family, self.evidence_slot)
        source = batch["input_ids"][:, :self.prefix_length - 1]
        text = self.token_embed(source) + sinusoid(source.shape[1], WIDTH, source.device)
        padding = torch.cat([torch.zeros(slots.shape[:2], dtype=torch.bool, device=source.device),
                             source == self.pad_id], dim=1)
        return torch.cat([slots.to(text.dtype), text], dim=1), padding

    def _logits(self, target: torch.Tensor, memory: torch.Tensor, padding: Optional[torch.Tensor]) -> torch.Tensor:
        length = target.shape[1]
        x = self.token_embed(target) + self.position_embed(torch.arange(length, device=target.device)).unsqueeze(0)
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool, device=target.device), diagonal=1)
        hidden = self.layers(x, memory, tgt_mask=causal, tgt_key_padding_mask=target == self.pad_id,
                             memory_key_padding_mask=padding)
        return self.lm_head(self.out_norm(hidden))

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Logits of the label positions text_offset.. (the decoder input starts at BOS)."""
        memory, padding = self.memory(batch)
        return self._logits(batch["input_ids"][:, self.text_offset:], memory, padding)

    @torch.no_grad()
    def generate(self, batch: Dict[str, torch.Tensor], eos_id: int, max_new_tokens: int = MAX_REPORT_TOKENS - 1,
                 seed: Optional[torch.Tensor] = None, *_unused) -> torch.Tensor:
        """seed (prefix + BOS) + greedy ids, until every row has emitted EOS or MAX_REPORT_TOKENS is reached."""
        memory, padding = self.memory(batch)
        tokens = seed[:, self.text_offset:]
        for _ in range(min(max_new_tokens, MAX_REPORT_TOKENS - 1)):
            nxt = self._logits(tokens, memory, padding)[:, -1].float().argmax(dim=-1, keepdim=True)
            tokens = torch.cat([tokens, nxt], dim=1)
            if bool((tokens == eos_id).any(dim=1).all()):
                break
        return torch.cat([seed[:, :self.text_offset], tokens], dim=1)


# ----------------------------------------------------------------------------------------------------------- data
def _split_data(split: str, records_root: Path, tokenizer, arm: str, reports: bool = True):
    from src.common import paths
    from src.common.reports import read_volume_list
    from src.ecw import retrieval
    from src.ecw.conditioning import EvidenceConditioningIndex
    from src.ecw.data import WriterDataset
    from src.ecw.train import region_combined_targets
    from src.edm.evidence import aux
    index = EvidenceConditioningIndex(records_root)
    volumes = [v.removesuffix(".nii.gz") for v in read_volume_list(paths.SPLITS / f"{split}_volumes.txt")]
    volumes = [v for v in volumes if (records_root / f"{v}.jsonl").is_file()]
    targets = region_combined_targets(paths.reports_csv(split), volumes) if reports else None
    dataset = WriterDataset(volumes, index, paths.FEATURES / split, tokenizer, arm, reports=targets,
                            mined=aux.load_present(split), exemplars=retrieval.load_file(paths.EXEMPLARS / f"{split}.json"),
                            volume_root=paths.VOLUME_CACHE if not arm_flags(arm)[0] else None)
    return index, volumes, targets, dataset


class _NoImage(torch.utils.data.Dataset):
    """EDM-on rows never read the image: a zero placeholder keeps the batch layout without loading features."""

    def __init__(self, dataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, i):
        d = self.dataset
        volume, source = d.volumes[i], d.volumes[d.evidence_source[i]]
        from src.ecw.data import verbalise
        evidence = d.index.get(source)
        prefix = verbalise(evidence["evidence_state"], d.global_findings, d.global_slots,
                           d.mined.get(source, ()), d.exemplars.get(source, ""))
        ids = d.tokenizer.encode(d.reports[volume] if d.reports is not None else "", prefix)
        return {"volume_id": volume, "evidence_source": source, "a_vis_seq": torch.zeros(1),
                "input_ids": torch.tensor(ids[:-1], dtype=torch.long), "labels": torch.tensor(ids[1:], dtype=torch.long),
                **evidence}


def _loader(dataset, tokenizer, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    from src.ecw.data import collate
    source = dataset if dataset.volume_root is not None else _NoImage(dataset)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(source, batch_size=batch_size, shuffle=shuffle, generator=generator if shuffle else None,
                      num_workers=8 if dataset.volume_root is not None else 4, pin_memory=True,
                      collate_fn=partial(collate, pad_id=tokenizer.pad_id, prefix_length=tokenizer.prefix_length))


def _generate(model, loader, tokenizer, device) -> Dict[str, str]:
    model.eval()
    out = {}
    for batch in loader:
        batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
        seed = batch["input_ids"][:, :tokenizer.prefix_length]
        with torch.autocast(device.type, dtype=torch.bfloat16):
            ids = model.generate(batch, tokenizer.eos_id, MAX_REPORT_TOKENS - 1, seed)
        for row, volume in enumerate(batch["volume_id"]):
            out[volume] = tokenizer.decode(ids[row].tolist())
    return out


def _bleu(hypotheses: Dict[str, str], references: Dict[str, str], order: int) -> float:
    from src.common.metrics.fast_bleu import bleu, tokens
    return float(np.mean([bleu(tokens(hypotheses[v]), tokens(references[v]), order=order) if hypotheses[v].split() else 0.0
                          for v in references]))


# ---------------------------------------------------------------------------------------------------------- train
def train(args) -> None:
    from src.common import paths
    from src.ecw.data import verbalise
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    evidence_on = arm_flags(args.arm)[0]
    prefix_slots = PREFIX_WORDS if evidence_on else 0
    index, volumes, targets, dataset = _split_data("train", paths.REFINED / "train", None, args.arm)
    texts = [targets[v] for v in volumes]
    if evidence_on:
        texts += [verbalise(dataset.index.get(v)["evidence_state"], dataset.global_findings, dataset.global_slots,
                            dataset.mined.get(v, ()), dataset.exemplars.get(v, "")) for v in volumes]
    tokenizer = WordTokenizer.build(texts, prefix_slots)
    dataset.tokenizer = tokenizer
    dev_index, _, dev_targets, dev_set = _split_data("dev", paths.CT_REFINED / "dev", tokenizer, args.arm)
    if list(dev_index.record_ids) != list(index.record_ids):
        raise SystemExit("dev records have a different evidence slot order")
    loader = _loader(dataset, tokenizer, BATCH, shuffle=True, seed=args.seed)
    dev_loader = _loader(dev_set, tokenizer, 64, shuffle=False)
    model = BaseWriter(index, args.arm, len(tokenizer), tokenizer.pad_id, tokenizer.prefix_length).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = -(-len(loader) // ACCUMULATE)
    total, warmup = steps_per_epoch * EPOCHS, steps_per_epoch

    def schedule(step: int) -> float:
        if step < warmup:
            return step / max(warmup, 1)
        progress = (step - warmup) / max(total - warmup, 1)
        return max(MIN_LR / LR, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    offset = model.text_offset
    print(f"{args.arm}: {len(volumes)} train volumes, vocabulary {len(tokenizer)}, "
          f"{sum(p.numel() for p in model.parameters()):,} weights", flush=True)
    history, best, best_state = [], (-1.0, 0), None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        started, running, batches = time.time(), 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(loader, 1):
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
            group = min(ACCUMULATE, len(loader) - (i - 1) // ACCUMULATE * ACCUMULATE)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch)
                loss = criterion(logits.reshape(-1, logits.shape[-1]).float(), batch["labels"][:, offset:].reshape(-1))
            (loss / group).backward()
            running, batches = running + float(loss.detach()), batches + 1
            if i % ACCUMULATE and i != len(loader):
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        hypotheses = _generate(model, dev_loader, tokenizer, device)
        score = _bleu(hypotheses, dev_targets, 4)
        history.append({"epoch": epoch, "train_loss": running / max(batches, 1), "dev_bleu4": score,
                        "dev_bleu1": _bleu(hypotheses, dev_targets, 1),
                        "dev_distinct": len(set(hypotheses.values())), "seconds": round(time.time() - started)})
        if score > best[0]:
            best = (score, epoch)
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        print(f"epoch {epoch} loss {history[-1]['train_loss']:.4f} dev BLEU-4 {100 * score:.2f} "
              f"BLEU-1 {100 * history[-1]['dev_bleu1']:.2f} "
              f"distinct {history[-1]['dev_distinct']} ({history[-1]['seconds']}s)" + (" (best)" if best[1] == epoch else ""),
              flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".pt.tmp")
    torch.save({"model": best_state, "decoder": "v1base", "arm": args.arm, "itos": tokenizer.itos,
                "prefix_slots": prefix_slots, "slots": list(index.record_ids), "best_epoch": best[1],
                "best_dev_bleu4": best[0], "history": history, "args": {k: str(v) for k, v in vars(args).items()}},
               temporary)
    os.replace(temporary, args.output)
    (args.output.parent / "history.json").write_text(json.dumps(history, indent=1) + "\n")
    print(f"best epoch {best[1]} dev BLEU-4 {100 * best[0]:.2f} -> {args.output}", flush=True)


def load(checkpoint: Path, index, device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("decoder") != "v1base":
        raise SystemExit(f"{checkpoint} is not a base writer of src.ablation.v1base")
    if list(payload["slots"]) != list(index.record_ids):
        raise SystemExit("checkpoint evidence slot order differs from the records manifest")
    tokenizer = WordTokenizer(payload["itos"], int(payload["prefix_slots"]))
    model = BaseWriter(index, payload["arm"], len(tokenizer), tokenizer.pad_id, tokenizer.prefix_length)
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval(), tokenizer, payload


# --------------------------------------------------------------------------------------------------------- decode
def decode(args) -> None:
    from src.common import paths
    from src.common.runtime import sha256_file
    from src.ecc.completion import complete_report, decision_row, evidence_row
    from src.ecc.phrases import load_bank
    from src.ecw.conditioning import EvidenceConditioningIndex
    from src.ecw.recase import load_table
    device = torch.device("cuda")
    records = paths.CT_REFINED / args.split
    model, tokenizer, payload = load(args.checkpoint, EvidenceConditioningIndex(records), device)
    _, volumes, _, dataset = _split_data(args.split, records, tokenizer, payload["arm"], reports=False)
    narratives = _generate(model, _loader(dataset, tokenizer, 64, shuffle=False), tokenizer, device)
    table, bank = load_table(paths.RECASE_TABLE), load_bank(paths.PHRASE_BANK)
    rows = []
    for i, volume in enumerate(volumes):
        present = (decision_row(args.decisions_root, volume) if args.decisions_root is not None else
                   evidence_row(dataset.index.get(volume)["evidence_state"], dataset.global_findings, dataset.global_slots))
        rows.append({"volume": volume, "evidence_source": volume,
                     "generated": complete_report(narratives[volume], present, table, bank),
                     "narrative": narratives[volume]})
    target = paths.WRITER / "decodes" / args.name / "generations.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps({
        "run_id": args.name, "seed": int(payload["args"].get("seed", 0)), "arm": payload["arm"], "decoder": "v1base",
        "swap_evidence": False, "completion": True, "split": args.split, "records_root": str(records),
        "decisions_root": str(args.decisions_root or records), "num_beams": 1, "length_penalty": 1.0,
        "weights_sha256": sha256_file(args.checkpoint), "generations": rows}, indent=1) + "\n")
    os.replace(temporary, target)
    print(f"{args.name}: {len(rows)} reports ({len(set(narratives.values()))} distinct narratives) -> {target}", flush=True)


# -------------------------------------------------------------------------------------------------------- extract
def extract(args) -> None:
    from src.common import paths
    from src.common.runtime import sha256_file
    from src.ablation.vanilla_head import split_volumes
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if payload.get("decoder") != "v1base" or payload.get("arm") != "image":
        raise SystemExit(f"{args.checkpoint} is not an image-arm base writer")
    encoder = VolumeEncoder()
    encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in payload["model"].items()
                             if k.startswith("encoder.")})
    device = torch.device("cuda")
    encoder = encoder.to(device).eval()
    for split in ("train", "dev", "valid"):
        target = args.out / split
        if (target / "manifest.json").is_file():
            print(f"skip {split}: {target}/manifest.json exists", flush=True)
            continue
        target.mkdir(parents=True, exist_ok=True)
        volumes = split_volumes(split)
        for start in range(0, len(volumes), 16):
            names = volumes[start:start + 16]
            batch = torch.from_numpy(np.stack([np.load(paths.VOLUME_CACHE / f"{v}.npy") for v in names])).to(device)
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
                tokens = encoder(batch)
            for name, row in zip(names, tokens):
                torch.save({"a_vis_seq": row.to(torch.float16).cpu()}, target / f"{name}.nii.gz.pt")
        (target / "manifest.json").write_text(json.dumps({
            "split": split, "volumes": len(volumes), "tokens": [1, WIDTH],
            "producer": "3D ResNet-18 base encoder (src.ablation.v1base)", "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": sha256_file(args.checkpoint)}, indent=1) + "\n")
        print(f"{split}: {len(volumes)} volumes -> {target}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--arm", choices=("image", "evidence"), required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--output", type=Path, required=True)
    d = sub.add_parser("decode")
    d.add_argument("--checkpoint", type=Path, required=True)
    d.add_argument("--split", choices=("valid", "dev"), required=True)
    d.add_argument("--name", required=True)
    d.add_argument("--decisions-root", type=Path, default=None)
    e = sub.add_parser("extract")
    e.add_argument("--checkpoint", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"train": train, "decode": decode, "extract": extract}[args.command](args)


if __name__ == "__main__":
    main()
