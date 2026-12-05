"""Train a writer (region-combined targets; default: BioGPT, arm `evidence`, the reported system).

Inputs: train evidence records (refined), train image features, train_region_report.csv, train volume list; for the
epoch choice, the dev split as decoded (CT-only refined records, dev features, region-combined dev reports).
Output: one checkpoint {model, vocabulary, slots, args, dev_loss, best_epoch}; <output dir>/train_metrics.json.

    torchrun --standalone --nproc_per_node=2 -m src.ecw.train --seed 42 --new-learning-rate 2e-4

Module ablation (stage 20 passes --output): `--decoder vanilla` trains the vanilla encoder-decoder of
`src.ablation.vanilla` from scratch (with `--arm image` it reads the cached volume, `--volume-root`); `--arm image
--from-volume` trains the BioGPT writer with its own vanilla 3D ViT encoder on the cached volume (the encoder is a
newly initialised part); `--arm image` alone reads the image tokens of `--features-dir` / `--dev-features-dir`.
Recipe, the same for every writer: AdamW with two parameter groups, the pretrained BioGPT weights at
`--learning-rate` and every newly initialised weight (conditioner, prefix projection and the volume encoder; every weight of the vanilla
encoder-decoder) at `--new-learning-rate`. With `--align-epochs N` (the recipe of src.ecw.recipe) the first N epochs
train only the newly initialised weights, the pretrained weights frozen, so that the new input path learns to carry
the input before BioGPT adapts to it (the alignment stage of LLaVA, Liu et al., NeurIPS 2023); then all weights train
for `--epochs`. Each phase has its own one-cycle schedule. After each epoch the token cross-entropy on dev is measured;
the weights of the joint epoch with the lowest dev loss are kept. `--records-root` and `--exemplars`
pick the evidence an evidence-arm writer reads (default: the reported system's).

Effective batch = --batch-size x number of ranks x --accumulate (one GPU: 16 x 1 x 2 = 32).
"""
from __future__ import annotations

import argparse
import gc
import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from src.common import paths
from src.common.reports import NO_REGION_ROWS, load_region_combined, load_reports, read_volume_list
from src.ecw.conditioning import EvidenceConditioningIndex
from src.ecw.data import ARMS, REPORTED_ARM, WriterDataset, collate
from src.ecw.model import BIOGPT_ID, DECODERS, MAX_NEW_TOKENS, MAX_REPORT_TOKENS, PREFIX_SLOTS, build_writer
from src.common.runtime import init_process, is_main, log, world_size
from src.ecw.tokenizer import BioGPTTokenizer

WEIGHT_DECAY = 0.01
CLIP_NORM = 1.0
WARMUP_FRACTION = 0.1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arm", choices=ARMS, default=REPORTED_ARM)
    parser.add_argument("--decoder", choices=DECODERS, default="biogpt")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16, help="per rank")
    parser.add_argument("--accumulate", type=int, default=1, help="micro-batches per optimizer step")
    parser.add_argument("--learning-rate", type=float, default=5e-5, help="pretrained BioGPT weights")
    parser.add_argument("--new-learning-rate", type=float, default=None,
                        help="newly initialised weights (default: --learning-rate)")
    parser.add_argument("--dev-records", type=Path, default=paths.CT_REFINED / "dev")
    parser.add_argument("--biogpt", default=BIOGPT_ID, help="BioGPT hub id or local directory")
    parser.add_argument("--records-root", type=Path, default=paths.REFINED / "train")
    parser.add_argument("--features-dir", type=Path, default=paths.FEATURES / "train")
    parser.add_argument("--dev-features-dir", type=Path, default=paths.FEATURES / "dev")
    parser.add_argument("--volume-root", type=Path, default=None,
                        help="cached volumes (default for the vanilla image arm and --from-volume: VOLUME_CACHE)")
    parser.add_argument("--volume-encoder", choices=("vit", "resnet"), default="vit",
                        help="with --from-volume: the vanilla 3D ViT or the 3D ResNet-18 of src.ablation.v1base")
    parser.add_argument("--from-volume", action="store_true",
                        help="BioGPT image arm: read the cached volume through a vanilla 3D ViT encoder trained with it")
    parser.add_argument("--align-epochs", type=int, default=0,
                        help="epochs training only the newly initialised weights before the joint --epochs")
    parser.add_argument("--train-volumes", type=Path, default=paths.SPLITS / "train_volumes.txt")
    parser.add_argument("--reports-csv", type=Path, default=None, help="default: train_region_report.csv")
    parser.add_argument("--exemplars", type=Path, default=paths.EXEMPLARS / "train.json",
                        help="retrieved exemplar per volume (src.ecw.retrieval)")
    parser.add_argument("--output", type=Path, default=None, help="default: <WRITER>/seed<seed>/model.pt (other arms or decoders: <WRITER>/ablation/<arm>[_<decoder>]/seed<seed>/model.pt)")
    parser.add_argument("--log-every", type=int, default=50, help="log the loss every N steps")
    args = parser.parse_args()
    args.reports_csv = args.reports_csv or paths.reports_csv("train")
    args.new_learning_rate = args.new_learning_rate or args.learning_rate
    if args.from_volume and (args.decoder != "biogpt" or args.arm != "image"):
        raise SystemExit("--from-volume is for the BioGPT writer of the image arm")
    if args.arm == "image" and (args.decoder == "vanilla" or args.from_volume):
        args.volume_root = args.volume_root or paths.VOLUME_CACHE
    name = args.arm + ("" if args.decoder == "biogpt" else f"_{args.decoder}")
    home = paths.WRITER if name == REPORTED_ARM else paths.WRITER / "ablation" / name
    args.output = args.output or home / f"seed{args.seed}" / "model.pt"
    return args


def region_combined_targets(reports_csv: Path, volumes: list) -> dict:
    """Region-combined report per volume; the two volumes without region rows keep their full report."""
    targets = load_region_combined(reports_csv, [v for v in volumes if v not in NO_REGION_ROWS])
    fallback = [v for v in volumes if v in NO_REGION_ROWS]
    if fallback:
        targets.update(load_reports(reports_csv, fallback))
    return targets


def development_loader(args, tokenizer, index) -> DataLoader:
    """The dev split as decoded (CT-only refined records, dev exemplars), with its region-combined reports."""
    from src.edm.evidence import aux
    from src.ecw import retrieval
    dev_index = EvidenceConditioningIndex(args.dev_records)
    if list(dev_index.record_ids) != list(index.record_ids):
        raise SystemExit("dev records have a different evidence slot order")
    volumes = [v.removesuffix(".nii.gz") for v in read_volume_list(paths.SPLITS / "dev_volumes.txt")]
    volumes = [v for v in volumes if (args.dev_records / f"{v}.jsonl").is_file()]
    targets = region_combined_targets(paths.reports_csv("dev"), volumes)
    dataset = WriterDataset(volumes, dev_index, args.dev_features_dir, tokenizer, args.arm, reports=targets,
                            mined=aux.load_present("dev"), exemplars=retrieval.load_file(paths.EXEMPLARS / "dev.json"),
                            volume_root=args.volume_root)
    sampler = DistributedSampler(dataset, shuffle=False, drop_last=False) if dist.is_initialized() else None
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=False, sampler=sampler, num_workers=workers(args),
                      pin_memory=True, collate_fn=partial(collate, pad_id=tokenizer.pad_id,
                                                          prefix_length=tokenizer.prefix_length))


def workers(args) -> int:
    return 8 if args.volume_root is not None else 4


@torch.no_grad()
def dev_loss(model, loader, device) -> float:
    """Token-weighted cross-entropy of the report tokens on dev (summed over ranks)."""
    model.eval()
    criterion = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
    total = torch.zeros(2, device=device, dtype=torch.float64)
    for batch in loader:
        batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(batch)
        labels = batch["labels"][:, model.text_offset:].reshape(-1)
        total[0] += criterion(logits.reshape(-1, logits.shape[-1]).float(), labels).double()
        total[1] += (labels != -100).sum()
    if dist.is_initialized():
        dist.all_reduce(total)
    model.train()
    return float(total[0] / total[1].clamp_min(1))


def fit(inner, groups, epochs, *, loader, sampler, dev_loader, args, device, local_rank, offset, first_epoch, name):
    """Train the weights of `groups` for `epochs` (AdamW, one-cycle) -> (dev losses, best loss, best epoch, best state);
    epochs are numbered from `first_epoch`."""
    log(f"{name}: " + ", ".join(f"{g['name']} {sum(p.numel() for p in g['params']):,} at lr {g['lr']:g}" for g in groups))
    model = DistributedDataParallel(inner, device_ids=[local_rank]) if dist.is_initialized() else inner
    optimizer = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[g["lr"] for g in groups],
        total_steps=max(1, -(-len(loader) // args.accumulate) * epochs), pct_start=WARMUP_FRACTION)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)
    step = 0
    dev_losses, best_loss, best_epoch, best_state = [], float("inf"), 0, None
    for epoch in range(first_epoch, first_epoch + epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        total, batches = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(loader, 1):
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                     for k, v in batch.items()}
            group = min(args.accumulate, len(loader) - (i - 1) // args.accumulate * args.accumulate)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch)
                loss = criterion(logits.reshape(-1, logits.shape[-1]).float(), batch["labels"][:, offset:].reshape(-1))
            (loss / group).backward()
            total += float(loss.detach())
            batches += 1
            if i % args.accumulate and i != len(loader):
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if args.log_every and step % args.log_every == 0:
                log(f"step {step} loss {float(loss.detach()):.4f}")
        mean_loss = total / max(batches, 1)
        if dist.is_initialized():
            reduced = torch.tensor([mean_loss], device=device)
            dist.all_reduce(reduced)
            mean_loss = float(reduced) / dist.get_world_size()
        dev = dev_loss(inner, dev_loader, device)
        dev_losses.append(dev)
        if dev < best_loss:
            best_loss, best_epoch = dev, epoch
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in inner.state_dict().items()}
        log(f"epoch {epoch} loss {mean_loss:.4f} dev loss {dev:.4f}" + (" (best)" if best_epoch == epoch else ""))
    return dev_losses, best_loss, best_epoch, best_state


def main() -> int:
    args = parse_args()
    device, local_rank = init_process(timeout_hours=1)
    torch.manual_seed(args.seed)

    index = EvidenceConditioningIndex(args.records_root)
    volumes = [v.removesuffix(".nii.gz") for v in read_volume_list(args.train_volumes)]
    volumes = [v for v in volumes if (args.records_root / f"{v}.jsonl").is_file()]
    targets = region_combined_targets(args.reports_csv, volumes)
    longest = "evidence " + " ; ".join(slot.finding.lower() for slot in index.global_slots)
    tokenizer = BioGPTTokenizer(args.biogpt, MAX_REPORT_TOKENS, PREFIX_SLOTS)
    if tokenizer.prefix_tokens_needed(longest) > PREFIX_SLOTS:
        raise SystemExit(f"the longest evidence prefix needs more than {PREFIX_SLOTS} tokens")

    from src.edm.evidence import aux
    from src.ecw import retrieval
    dataset = WriterDataset(volumes, index, args.features_dir, tokenizer, args.arm, reports=targets,
                            mined=aux.load_present("train"), exemplars=retrieval.load_file(args.exemplars),
                            volume_root=args.volume_root)
    sampler = (DistributedSampler(dataset, shuffle=True, seed=args.seed, drop_last=False)
               if dist.is_initialized() else None)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=(sampler is None), sampler=sampler,
                        num_workers=workers(args), pin_memory=True,
                        collate_fn=partial(collate, pad_id=tokenizer.pad_id,
                                           prefix_length=tokenizer.prefix_length))

    probe = (torch.from_numpy(np.load(args.volume_root / f"{volumes[0]}.npy")) if args.volume_root is not None else
             torch.load(args.features_dir / f"{volumes[0]}.nii.gz.pt", map_location="cpu", weights_only=True)["a_vis_seq"])
    visual_tokens, visual_dim = int(probe.shape[0]), int(probe.shape[1])
    # Model construction consumes the seeded RNG: nothing random may be drawn before it.
    model = build_writer(args.decoder, index, visual_dim, visual_tokens, args.biogpt, arm=args.arm,
                         volume_encoder=(("resnet" if args.volume_encoder == "resnet" else True)
                                         if args.from_volume else False)).to(device)
    offset = model.text_offset
    model.check_position_budget(MAX_REPORT_TOKENS, MAX_NEW_TOKENS)
    log(f"seed={args.seed} arm={args.arm} decoder={args.decoder} train={len(volumes)} slots={index.num_slots} vocab={len(tokenizer)} "
        f"image={'x'.join(map(str, probe.shape))} params={sum(p.numel() for p in model.parameters()):,} "
        f"effective batch {args.batch_size * world_size() * args.accumulate}")

    dev_loader = development_loader(args, tokenizer, index)
    phase = partial(fit, loader=loader, sampler=sampler, dev_loader=dev_loader, args=args, device=device,
                    local_rank=local_rank, offset=offset)
    align_losses = []
    if args.align_epochs:
        groups = model.parameter_groups(args.learning_rate, args.new_learning_rate)
        frozen = [p for g in groups if g["name"] != "new" for p in g["params"]]
        for p in frozen:
            p.requires_grad_(False)
        align_losses = phase(model, [g for g in groups if g["name"] == "new"], args.align_epochs,
                             first_epoch=1, name="align")[0]
        gc.collect()  # releases the alignment phase's DDP wrapper and its gradient hooks
        for p in frozen:
            p.requires_grad_(True)
    dev_losses, best_loss, best_epoch, best_state = phase(
        model, model.parameter_groups(args.learning_rate, args.new_learning_rate), args.epochs,
        first_epoch=args.align_epochs + 1, name="joint")
    best_epoch -= args.align_epochs

    if is_main():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        metrics = {"dev_loss": dev_losses, "best_epoch": best_epoch, "best_dev_loss": best_loss,
                   "learning_rate": args.learning_rate, "new_learning_rate": args.new_learning_rate,
                   "decoder": args.decoder, "arm": args.arm, "seed": args.seed, "epochs": args.epochs,
                   "align_epochs": args.align_epochs, "align_dev_loss": align_losses}
        torch.save({"model": best_state, "vocabulary": tokenizer.itos, "slots": list(index.record_ids),
                    "args": {k: str(v) for k, v in vars(args).items()}, **metrics}, args.output)
        (args.output.parent / "train_metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
        log(f"checkpoint of epoch {best_epoch} (dev loss {best_loss:.4f}) written to {args.output}")
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
