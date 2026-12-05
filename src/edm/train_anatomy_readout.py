"""Train the anatomy readout: region-supervised per-anatomy readout (195 anatomies, octant cell logits) on the frozen
region-token encoder, one GPU.

Inputs: the region-token encoder checkpoint, cached volumes, fine masks, region targets, anatomy inventory, split lists,
label tables.
Output: <checkpoint-dir>/best.pt ({epoch, model, history, columns, regions, seed}) and a metrics JSON.
Loss = global BCE + auxiliary region BCE + region-cell BCE (known cells only) + a hinge that makes the correct masks
beat another patient's masks. The checkpoint is chosen by (gates passed, performance gate, min gate ratio, AUROC).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader, DistributedSampler

from src.common import paths
from src.edm.data import UNKNOWN, RegionSupervisedDataset, read_inventory, usable_volumes
from src.edm.models import RegionSupervisedModel
from src.edm.encoder.metrics import brier_micro, macro_auroc
from src.edm.encoder.model import load_label_table

# Dev gates frozen from the region-token encoder baseline.
MIN_MACRO_AUROC, MIN_REGION_AUROC, MAX_BRIER = 0.8338444651, 0.65, 0.1540759353
MIN_WRONG_MASK_DELTA, MIN_REGION_WRONG_MASK_DELTA = 0.002, 0.01


def evaluate(model: RegionSupervisedModel, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    keys = ("main", "main_wrong_mask", "region", "region_wrong_mask")
    collected = {key: [] for key in (*keys, "target")}
    with torch.no_grad():
        for value, masks, available, wrong_masks, wrong_available, target, _ in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(value.to(device, non_blocking=True), masks.to(device, non_blocking=True),
                               available.to(device, non_blocking=True), wrong_masks.to(device, non_blocking=True),
                               wrong_available.to(device, non_blocking=True))
            for key in keys:
                collected[key].append(output[key].float().cpu().numpy())
            collected["target"].append(target.numpy())
    return {key: np.concatenate(value) for key, value in collected.items()}


def masked_bce(logits: torch.Tensor, target: torch.Tensor, known: torch.Tensor,
               positive_weight: torch.Tensor) -> torch.Tensor:
    """BCE over known cells only; unknown cells contribute nothing."""
    if not bool(known.any()):
        return logits.sum() * 0.0
    loss = functional.binary_cross_entropy_with_logits(logits, target.clamp_min(0), pos_weight=positive_weight,
                                                       reduction="none")
    return (loss * known).sum() / known.sum().clamp_min(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--volume-root", type=Path, default=paths.VOLUME_CACHE)
    parser.add_argument("--mask-root", type=Path, default=paths.FINE_MASKS)
    parser.add_argument("--target-root", type=Path, default=paths.REGION_TARGETS)
    parser.add_argument("--train-volumes", type=Path, default=paths.SPLITS / "train_volumes.txt")
    parser.add_argument("--dev-volumes", type=Path, default=paths.SPLITS / "dev_volumes.txt")
    parser.add_argument("--train-labels", type=Path, help="default: CT-RATE train labels")
    parser.add_argument("--valid-labels", type=Path, help="default: CT-RATE valid labels")
    parser.add_argument("--region-encoder-checkpoint", type=Path, default=paths.REGION_ENCODER_CKPT)
    parser.add_argument("--region-inventory", type=Path, default=paths.ANATOMY_INVENTORY)
    parser.add_argument("--checkpoint-dir", type=Path, default=paths.READOUT_CKPT.parent)
    parser.add_argument("--output", type=Path, help="metrics JSON (default: <checkpoint-dir>/metrics.json)")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--evaluation-batch", type=int, default=16)
    parser.add_argument("--region-lr", type=float, default=3e-4)
    parser.add_argument("--cell-weight", type=float, default=2.0, help="weight of the region-cell loss")
    parser.add_argument("--auxiliary-weight", type=float, default=0.5, help="weight of the region-only BCE")
    parser.add_argument("--counterfactual-weight", type=float, default=1.0, help="weight of the wrong-mask hinge")
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--max-train", type=int, help="use a seeded random subset of this size (default: all)")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--encoder-stage", type=int, default=3, choices=(3, 4))
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--fusion-logit-init", type=float, default=-1.0)
    parser.add_argument("--selection-window", type=int, default=3,
                        help="epochs averaged for the wrong-mask gate ratios")
    args = parser.parse_args()

    mask_indices, region_names = read_inventory(args.region_inventory)
    device = torch.device("cuda")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    labels, columns = load_label_table(args.train_labels or paths.label_csv("train"),
                                       args.valid_labels or paths.label_csv("valid"))
    train = usable_volumes(args.train_volumes, labels, args.volume_root, args.mask_root, args.target_root)
    dev = usable_volumes(args.dev_volumes, labels, args.volume_root, args.mask_root, args.target_root)
    random.Random(args.seed).shuffle(train)
    train = train[: args.max_train] if args.max_train else train
    y_train = labels.loc[train, columns].to_numpy(dtype=np.float32)
    y_dev = labels.loc[dev, columns].to_numpy(dtype=np.float32)
    print(f"train={len(train)} dev={len(dev)} regions={len(region_names)} stage={args.encoder_stage} "
          f"top_k={args.top_k} cell_weight={args.cell_weight}", flush=True)

    def dataset(volumes: list[str], targets: np.ndarray) -> RegionSupervisedDataset:
        return RegionSupervisedDataset(volumes, targets, args.volume_root, args.mask_root, args.target_root,
                                       mask_indices, len(columns))

    train_set = dataset(train, y_train)
    # Sampler with its default seed (0): the epoch order is part of the recorded run.
    sampler = DistributedSampler(train_set, num_replicas=1, rank=0, shuffle=True)
    train_loader = DataLoader(train_set, batch_size=args.batch, sampler=sampler, num_workers=6,
                              pin_memory=True, drop_last=True)
    dev_loader = DataLoader(dataset(dev, y_dev), batch_size=args.evaluation_batch, shuffle=False,
                            num_workers=6, pin_memory=True)

    model = RegionSupervisedModel(len(columns), len(region_names), args.region_encoder_checkpoint, args.encoder_stage,
                                  args.top_k, args.fusion_logit_init).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.region_lr, weight_decay=0.01, fused=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.region_lr, total_steps=args.epochs * len(train_loader), pct_start=0.2)
    prevalence = y_train.mean(0).clip(1e-3, 1 - 1e-3)
    positive_weight = torch.tensor((1 - prevalence) / prevalence, device=device)
    cell_positive_weight = torch.tensor(1.0, device=device)

    def bce(logits: torch.Tensor, target: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
        return functional.binary_cross_entropy_with_logits(logits, target, pos_weight=positive_weight,
                                                           reduction=reduction)

    history: list[dict] = []
    best_score, best_epoch, stale = None, 0, 0
    started = time.time()
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        model.train()
        total = 0.0
        for value, masks, available, wrong_masks, wrong_available, target, cells in train_loader:
            value, masks, available = (x.to(device, non_blocking=True) for x in (value, masks, available))
            wrong_masks, wrong_available = (x.to(device, non_blocking=True) for x in (wrong_masks, wrong_available))
            target, cells = target.to(device, non_blocking=True), cells.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(value, masks, available, wrong_masks, wrong_available)
                main = bce(output["main"].float(), target)
                region = bce(output["region"].float(), target)
                cell = masked_bce(output["cells"].float(), cells, (cells != UNKNOWN).float(), cell_positive_weight)
                # Separate per-element BCE calls (not the means above) keep the gradient sums in a fixed order.
                hinge = (functional.relu(args.margin + bce(output["main"].float(), target, "none")
                                         - bce(output["main_wrong_mask"].float(), target, "none")).mean()
                         + functional.relu(args.margin + bce(output["region"].float(), target, "none")
                                           - bce(output["region_wrong_mask"].float(), target, "none")).mean())
                loss = (main + args.auxiliary_weight * region + args.cell_weight * cell
                        + args.counterfactual_weight * hinge)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += float(loss.detach())

        evaluated = evaluate(model, dev_loader, device)
        target = evaluated["target"]
        normal, wrong = macro_auroc(evaluated["main"], target), macro_auroc(evaluated["main_wrong_mask"], target)
        region_only = macro_auroc(evaluated["region"], target)
        region_wrong = macro_auroc(evaluated["region_wrong_mask"], target)
        current = {"epoch": epoch + 1, "train_loss": total / max(len(train_loader), 1), "macro_auroc": normal,
                   "brier_micro": brier_micro(evaluated["main"], target), "wrong_mask_delta": normal - wrong,
                   "region_only_auroc": region_only, "region_only_wrong_mask_delta": region_only - region_wrong}
        history.append(current)
        print(f"dev_epoch={epoch + 1} metrics={json.dumps(current, sort_keys=True)}", flush=True)
        window = min(args.selection_window, len(history))
        recent = history[-window:]
        main_ratio = sum(i["wrong_mask_delta"] for i in recent) / window / MIN_WRONG_MASK_DELTA
        region_ratio = sum(i["region_only_wrong_mask_delta"] for i in recent) / window / MIN_REGION_WRONG_MASK_DELTA
        performance = (current["macro_auroc"] >= MIN_MACRO_AUROC and current["region_only_auroc"] >= MIN_REGION_AUROC
                       and current["brier_micro"] <= MAX_BRIER)
        score = (int(performance and main_ratio >= 1 and region_ratio >= 1), int(performance),
                 min(main_ratio, region_ratio), current["macro_auroc"])
        improved = best_score is None or score > best_score
        if improved:
            best_score, best_epoch = score, epoch + 1
            args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            temporary = args.checkpoint_dir / "best.pt.tmp"
            torch.save({"epoch": epoch + 1, "model": model.state_dict(), "history": history, "columns": columns,
                        "regions": region_names, "seed": args.seed}, temporary)
            os.replace(temporary, args.checkpoint_dir / "best.pt")
        stale = 0 if improved else stale + 1
        if stale >= args.patience:
            break

    output = args.output or args.checkpoint_dir / "metrics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "seed": args.seed, "region_lr": args.region_lr, "cell_weight": args.cell_weight,
        "auxiliary_weight": args.auxiliary_weight, "counterfactual_weight": args.counterfactual_weight,
        "margin": args.margin, "encoder_stage": args.encoder_stage, "top_k": args.top_k,
        "selection_window": args.selection_window, "fusion_logit_init": args.fusion_logit_init,
        "per_gpu_batch": args.batch, "n_train": len(train), "n_dev": len(dev), "best_epoch": best_epoch,
        "history": history, "labels": columns, "duration_seconds": time.time() - started}, indent=2) + "\n")


if __name__ == "__main__":
    main()
