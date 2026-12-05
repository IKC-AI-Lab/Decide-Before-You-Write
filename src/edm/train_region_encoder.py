"""Train the region-token encoder: the 3D encoder plus ten mask-pooled coarse-region tokens (DDP, bf16), selected by dev
macro-AUROC.

Inputs: the 3D encoder checkpoint, cached volumes, coarse region masks, split lists, CT-RATE label tables.
Output: <checkpoint-dir>/best.pt ({epoch, model, best_macro_auroc, history, columns, seed}) and a metrics JSON.
Launch with torchrun; the recorded run used 2 GPUs at --batch 8 per GPU.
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
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from src.common import paths
from src.edm.data import RegionDataset, usable_volumes
from src.edm.models import RegionEncoderModel
from src.edm.encoder.metrics import brier_micro, macro_auroc
from src.edm.encoder.model import load_label_table

# What the region-token encoder adds on top of the 3D encoder; every other parameter must come from the 3D encoder
# checkpoint.
NEW_PARAMETERS = {"fusion_scale", "region_projection.weight", "region_attention.weight",
                  "region_attention.bias", "region_norm.weight", "region_norm.bias"}


def load_encoder(model: RegionEncoderModel, checkpoint: Path) -> None:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if set(missing) != NEW_PARAMETERS or unexpected:
        raise RuntimeError(f"Unexpected 3D encoder mapping: missing={missing}, unexpected={unexpected}")


def evaluate(model: RegionEncoderModel, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_all, targets_all = [], []
    with torch.no_grad():
        for value, masks, available, target in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(value.to(device, non_blocking=True), masks.to(device, non_blocking=True),
                                  available.to(device, non_blocking=True))
            logits_all.append(logits.float().cpu().numpy())
            targets_all.append(target.numpy())
    return np.concatenate(logits_all), np.concatenate(targets_all)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--volume-root", type=Path, default=paths.VOLUME_CACHE)
    parser.add_argument("--mask-root", type=Path, default=paths.COARSE_MASKS)
    parser.add_argument("--train-volumes", type=Path, default=paths.SPLITS / "train_volumes.txt")
    parser.add_argument("--dev-volumes", type=Path, default=paths.SPLITS / "dev_volumes.txt")
    parser.add_argument("--train-labels", type=Path, help="default: CT-RATE train labels")
    parser.add_argument("--valid-labels", type=Path, help="default: CT-RATE valid labels")
    parser.add_argument("--encoder-checkpoint", type=Path, default=paths.ENCODER_CKPT)
    parser.add_argument("--checkpoint-dir", type=Path, default=paths.REGION_ENCODER_CKPT.parent)
    parser.add_argument("--output", type=Path, help="metrics JSON (default: <checkpoint-dir>/metrics.json)")
    parser.add_argument("--batch", type=int, default=8, help="per GPU")
    parser.add_argument("--evaluation-batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-5, help="encoder and global head")
    parser.add_argument("--region-lr", type=float, default=1e-4, help="region-token parameters")
    parser.add_argument("--max-train", type=int, help="use a seeded random subset of this size (default: all)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    dist.init_process_group("nccl")
    rank, local_rank, world = dist.get_rank(), int(os.environ["LOCAL_RANK"]), dist.get_world_size()
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    random.seed(args.seed)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)

    labels, columns = load_label_table(args.train_labels or paths.label_csv("train"),
                                       args.valid_labels or paths.label_csv("valid"))
    train = usable_volumes(args.train_volumes, labels, args.volume_root, args.mask_root)
    dev = usable_volumes(args.dev_volumes, labels, args.volume_root, args.mask_root)
    random.Random(args.seed).shuffle(train)
    train = sorted(train[: args.max_train] if args.max_train else train)
    y_train = labels.loc[train, columns].to_numpy(np.float32)
    y_dev = labels.loc[dev, columns].to_numpy(np.float32)

    train_data = RegionDataset(train, y_train, args.volume_root, args.mask_root, True)
    sampler = DistributedSampler(train_data, shuffle=True, seed=args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch, sampler=sampler, num_workers=4,
                              pin_memory=True, drop_last=True, persistent_workers=True)
    dev_loader = DataLoader(RegionDataset(dev, y_dev, args.volume_root, args.mask_root, False),
                            batch_size=args.evaluation_batch, num_workers=4, pin_memory=True, persistent_workers=True)

    model = RegionEncoderModel(len(columns))
    load_encoder(model, args.encoder_checkpoint)
    model = nn.SyncBatchNorm.convert_sync_batchnorm(model).to(device)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    base_parameters = list(model.module.encoder.parameters()) + list(model.module.head.parameters())
    region_parameters = (list(model.module.region_norm.parameters()) + list(model.module.region_attention.parameters())
                         + list(model.module.region_projection.parameters()) + [model.module.fusion_scale])
    optimizer = torch.optim.AdamW([{"params": base_parameters, "lr": args.lr},
                                   {"params": region_parameters, "lr": args.region_lr}],
                                  weight_decay=0.01, fused=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[args.lr, args.region_lr], total_steps=args.epochs * len(train_loader), pct_start=0.2)
    prevalence = y_train.mean(0).clip(1e-3, 1 - 1e-3)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - prevalence) / prevalence, device=device))

    started = time.time()
    history: list[dict] = []
    best_auc, stale = -1.0, 0
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        model.train()
        epoch_losses: list[float] = []
        for step, (value, masks, available, target) in enumerate(train_loader, 1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(value.to(device, non_blocking=True), masks.to(device, non_blocking=True),
                                  available.to(device, non_blocking=True))
                loss = criterion(logits, target.to(device, non_blocking=True))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_losses.append(float(loss.detach()))
            if rank == 0 and step % 50 == 0:
                print(f"epoch={epoch + 1} step={step}/{len(train_loader)} loss={np.mean(epoch_losses[-50:]):.6f}",
                      flush=True)
        dist.barrier()
        stop = False
        if rank == 0:
            logits, target = evaluate(model.module, dev_loader, device)
            auc = macro_auroc(logits, target)
            history.append({"epoch": epoch + 1, "train_loss": float(np.mean(epoch_losses)), "macro_auroc": auc,
                            "brier_micro": brier_micro(logits, target)})
            print(f"dev_epoch={epoch + 1} metrics={json.dumps(history[-1], sort_keys=True)}", flush=True)
            improved = auc > best_auc
            best_auc = max(best_auc, auc)
            stale = 0 if improved else stale + 1
            if improved:
                args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
                temporary = args.checkpoint_dir / "best.pt.tmp"
                torch.save({"epoch": epoch + 1, "model": model.module.state_dict(), "best_macro_auroc": best_auc,
                            "history": history, "columns": columns, "seed": args.seed}, temporary)
                os.replace(temporary, args.checkpoint_dir / "best.pt")
            stop = stale >= args.patience
        signal = torch.tensor([int(stop)], device=device)
        dist.broadcast(signal, 0)
        dist.barrier()
        if signal.item():
            break

    if rank == 0:
        output = args.output or args.checkpoint_dir / "metrics.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({
            "seed": args.seed, "lr": args.lr, "region_lr": args.region_lr, "per_gpu_batch": args.batch,
            "global_batch": args.batch * world, "epochs_requested": args.epochs, "epochs_completed": len(history),
            "n_train": len(train), "n_dev": len(dev), "best_macro_auroc": best_auc, "history": history,
            "labels": columns, "duration_seconds": time.time() - started}, indent=2) + "\n")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
