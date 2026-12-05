"""Train the 3D encoder from scratch on the 18 global findings (DDP, bf16), selected by dev macro-AUROC.

Inputs: cached 192x192x96 volumes, split lists, CT-RATE label tables. Output: <checkpoint-dir>/best.pt
({epoch, model, best_macro_auroc, history, columns, seed}) and a metrics JSON.
Launch with torchrun; the recorded run used 2 GPUs at --batch 8 per GPU (global batch 16).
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
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from src.common import paths
from src.common.data.intensity import exported_window
from src.edm.encoder.metrics import brier_micro, macro_auroc
from src.edm.encoder.model import EncoderModel, load_label_table, stem


class VolumeDataset(Dataset):
    def __init__(self, volumes: list[str], targets: np.ndarray, cache_root: Path, augment: bool) -> None:
        self.volumes, self.targets, self.cache_root, self.augment = volumes, targets, cache_root, augment

    def __len__(self) -> int:
        return len(self.volumes)

    def __getitem__(self, index: int):
        array = np.load(self.cache_root / f"{self.volumes[index]}.npy", allow_pickle=False).astype(np.float32)
        if self.augment:
            # Superior-inferior framing varies between patients: random shift along depth.
            shift = np.random.randint(-6, 7)
            if shift:
                array = np.roll(array, shift, axis=2)
            # Random left-right mirror (axis 0 of the (H, W, D) cache). Part of the recorded recipe even though
            # it makes the encoder blind to laterality.
            if np.random.random() < 0.5:
                array = array[::-1].copy()
            array = exported_window(array)   # 8-bit lung-window export
        return torch.from_numpy(np.ascontiguousarray(array)[None]), torch.from_numpy(self.targets[index])


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for value, target in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(value.to(device, non_blocking=True))
            predictions.append(logits.float().cpu().numpy())
            targets.append(target.numpy())
    return np.concatenate(predictions), np.concatenate(targets)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cache-root", type=Path, default=paths.VOLUME_CACHE)
    parser.add_argument("--train-volumes", type=Path, default=paths.SPLITS / "train_volumes.txt")
    parser.add_argument("--dev-volumes", type=Path, default=paths.SPLITS / "dev_volumes.txt")
    parser.add_argument("--train-labels", type=Path, help="default: CT-RATE train labels")
    parser.add_argument("--valid-labels", type=Path, help="default: CT-RATE valid labels")
    parser.add_argument("--checkpoint-dir", type=Path, default=paths.ENCODER_CKPT.parent)
    parser.add_argument("--output", type=Path, help="metrics JSON (default: <checkpoint-dir>/metrics.json)")
    parser.add_argument("--batch", type=int, default=8, help="per GPU")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-train", type=int, help="use a seeded random subset of this size (default: all)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init", type=Path, help="start from this 3D encoder checkpoint (e.g. the RadGenome one)")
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

    def usable(path: Path) -> list[str]:
        names = [stem(value) for value in path.read_text().splitlines()]
        return [v for v in names if v in labels.index and (args.cache_root / f"{v}.npy").is_file()]

    train, dev = usable(args.train_volumes), usable(args.dev_volumes)
    random.Random(args.seed).shuffle(train)
    train = sorted(train[: args.max_train] if args.max_train else train)
    y_train = labels.loc[train, columns].to_numpy(dtype=np.float32)
    y_dev = labels.loc[dev, columns].to_numpy(dtype=np.float32)

    sampler = DistributedSampler(VolumeDataset(train, y_train, args.cache_root, True), shuffle=True, seed=args.seed)
    train_loader = DataLoader(sampler.dataset, batch_size=args.batch, sampler=sampler, num_workers=4,
                              pin_memory=True, drop_last=True, persistent_workers=True)
    dev_loader = DataLoader(VolumeDataset(dev, y_dev, args.cache_root, False), batch_size=args.batch * 2,
                            shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    model = EncoderModel(len(columns))
    if args.init:
        saved = torch.load(args.init, map_location="cpu", weights_only=False)
        if list(saved["columns"]) != list(columns):
            raise SystemExit(f"{args.init} was trained on other labels")
        model.load_state_dict(saved["model"])
        if rank == 0:
            print(f"initialised from {args.init} (epoch {saved.get('epoch')})", flush=True)
    if world > 1:
        # Batch statistics over the global batch; with one process it is the same maths, only slower.
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = DDP(model.to(device), device_ids=[local_rank], output_device=local_rank)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_loader), pct_start=0.2)
    prevalence = y_train.mean(0).clip(1e-3, 1 - 1e-3)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - prevalence) / prevalence, device=device))

    started = time.time()
    history: list[dict] = []
    best_auc, stale = -1.0, 0
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        model.train()
        epoch_losses: list[float] = []
        optimizer.zero_grad(set_to_none=True)
        for step, (value, target) in enumerate(train_loader, start=1):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = criterion(model(value.to(device, non_blocking=True)), target.to(device, non_blocking=True))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            epoch_losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if rank == 0 and step % 50 == 0:
                print(f"epoch={epoch + 1} step={step}/{len(train_loader)} loss={np.mean(epoch_losses[-50:]):.6f} "
                      f"lr={scheduler.get_last_lr()[0]:.8f}", flush=True)
        dist.barrier()
        stop = False
        if rank == 0:
            logits, target = evaluate(model.module, dev_loader, device)
            auc = macro_auroc(logits, target)
            history.append({"epoch": epoch + 1, "train_loss": float(np.mean(epoch_losses)), "macro_auroc": auc,
                            "brier_micro": brier_micro(logits, target),
                            "lr": scheduler.get_last_lr()[0]})
            print(f"dev_epoch={epoch + 1} macro_auroc={auc:.6f} brier={history[-1]['brier_micro']:.6f}", flush=True)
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
        dist.broadcast(signal, src=0)
        dist.barrier()
        if signal.item():
            break

    if rank == 0:
        output = args.output or args.checkpoint_dir / "metrics.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({
            "seed": args.seed, "init": str(args.init) if args.init else None, "lr": args.lr, "per_gpu_batch": args.batch, "global_batch": args.batch * world,
            "epochs_requested": args.epochs, "epochs_completed": len(history), "n_train": len(train),
            "n_dev": len(dev), "best_macro_auroc": best_auc, "history": history, "labels": columns,
            "duration_seconds": time.time() - started}, indent=2) + "\n")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
