"""Train the anatomy head on cached 3D encoder features; select the epoch and the post-processing on dev.

Loss = BCE on the soft occupancy targets + per-channel soft-Dice (channels whose target is non-empty), for the
fine and the coarse output. The epoch with the best dev soft Dice over the 195 primary anatomies is kept; its
post-processing (value floor, availability mass thresholds) is then fitted on dev. Writes <out>/head.pt,
metrics.json and train.log.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader, Dataset

from src.common import paths
from src.edm.anatomy.model import AnatomyHead, Postprocess, apply_postprocess
from src.edm.anatomy.predict import Features, evaluate, soft_dice, summarize
from src.common.data.masks import REGIONS
from src.edm.data import read_inventory

FLOORS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2)
MASSES = (0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0)


class Batches(Dataset):
    """Pre-grouped batches: one memmap gather per item (sorted rows read sequentially)."""

    def __init__(self, data: Features, order: np.ndarray, batch: int) -> None:
        self.data = data
        self.groups = [np.sort(order[i:i + batch]) for i in range(0, len(order) - batch + 1, batch)]

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int):
        rows = self.groups[index]
        return tuple(torch.from_numpy(np.ascontiguousarray(self.data.arrays[n][rows]))
                     for n in ("stage3", "stage4", "fine", "coarse"))


def loss_terms(logits: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    bce = functional.binary_cross_entropy_with_logits(logits, target)
    dice, valid = soft_dice(logits.sigmoid(), target)
    return bce, (1 - dice)[valid].mean() if valid.any() else logits.sum() * 0


@torch.no_grad()
def fit_postprocess(model: AnatomyHead, data: Features, core: list[int], device: torch.device) -> tuple[Postprocess, dict]:
    """Floor by dev soft Dice, then the availability mass thresholds by dev agreement with `any(target > 0)`."""
    dice = {f: [np.zeros(210), np.zeros(210)] for f in FLOORS}
    masses = {f: ([], []) for f in FLOORS}
    truth = ([], [])
    for start in range(0, len(data.names), 16):
        rows = np.arange(start, min(start + 16, len(data.names)))
        item = data.batch(rows, device, ("stage3", "stage4", "fine", "coarse"))
        with torch.autocast(device.type, dtype=torch.bfloat16):
            fine, coarse = model(item["stage3"].float(), item["stage4"].float())
        fine, coarse = fine.float().sigmoid(), coarse.float().sigmoid()
        fine_target, coarse_target = item["fine"].float(), item["coarse"].float()
        truth[0].append((fine_target.flatten(2).amax(-1) > 0).cpu().numpy())
        truth[1].append((coarse_target.flatten(2).amax(-1) > 0).cpu().numpy())
        for floor in FLOORS:
            kept, _ = apply_postprocess(fine, floor, 0.0)
            value, valid = soft_dice(kept, fine_target)
            dice[floor][0] += (value * valid).sum(0).cpu().numpy()
            dice[floor][1] += valid.sum(0).cpu().numpy()
            masses[floor][0].append(torch.where(fine >= floor, fine, 0 * fine).flatten(2).sum(-1).cpu().numpy())
            masses[floor][1].append(torch.where(coarse >= floor, coarse, 0 * coarse).flatten(2).sum(-1).cpu().numpy())
    score = {f: float(np.mean((dice[f][0] / np.maximum(dice[f][1], 1))[core])) for f in FLOORS}
    floor = max(score, key=score.get)
    fine_truth, coarse_truth = np.concatenate(truth[0]), np.concatenate(truth[1])
    fine_mass, coarse_mass = np.concatenate(masses[floor][0]), np.concatenate(masses[floor][1])
    fine_accuracy = {m: float(((fine_mass >= m) == fine_truth)[:, core].mean()) for m in MASSES}
    coarse_accuracy = {m: float(((coarse_mass >= m) == coarse_truth).mean()) for m in MASSES}
    post = Postprocess(floor, max(fine_accuracy, key=fine_accuracy.get), max(coarse_accuracy, key=coarse_accuracy.get))
    return post, {"floor_dice": score, "fine_mass_accuracy": fine_accuracy, "coarse_mass_accuracy": coarse_accuracy}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=paths.ANATOMY)
    parser.add_argument("--train-features", type=Path, help="default: <ANATOMY_FEATURES>/train")
    parser.add_argument("--dev-features", type=Path, help="default: <ANATOMY_FEATURES>/dev")
    parser.add_argument("--inventory", type=Path, default=paths.ANATOMY_INVENTORY)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--bce-weight", type=float, default=20.0)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-train", type=int, help="first N train volumes only (smoke test)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    device = torch.device("cuda")
    args.out.mkdir(parents=True, exist_ok=True)

    train = Features("train", args.train_features)
    dev = Features("dev", args.dev_features)
    core, core_names = read_inventory(args.inventory)
    config = {"width": args.width}
    model = AnatomyHead(**config).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    count = min(len(train.names), args.max_train or len(train.names))
    steps_per_epoch = count // args.batch
    total, warmup = args.epochs * steps_per_epoch, steps_per_epoch

    def learning_rate(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        return 1e-2 * args.lr + 0.5 * (args.lr - 1e-2 * args.lr) * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))

    log = (args.out / "train.log").open("a")

    def say(message: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        log.write(line + "\n"), log.flush()

    say(f"{parameters / 1e6:.2f} M parameters; train {count} dev {len(dev.names)}; args {vars(args)}")
    best, best_epoch, history, step = -1.0, 0, [], 0
    for epoch in range(1, args.epochs + 1):
        started = time.time()
        order = np.random.permutation(count)
        loader = DataLoader(Batches(train, order, args.batch), batch_size=None, shuffle=False,
                            num_workers=args.workers, prefetch_factor=4, pin_memory=True)
        model.train()
        running = np.zeros(4)
        for stage3, stage4, fine, coarse in loader:
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step)
            stage3, stage4, fine, coarse = (t.to(device, non_blocking=True).float() for t in (stage3, stage4, fine, coarse))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fine_logits, coarse_logits = model(stage3, stage4)
            fine_bce, fine_dice = loss_terms(fine_logits.float(), fine)
            coarse_bce, coarse_dice = loss_terms(coarse_logits.float(), coarse)
            loss = args.bce_weight * (fine_bce + coarse_bce) + fine_dice + coarse_dice
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += np.array([fine_bce.item(), fine_dice.item(), coarse_bce.item(), coarse_dice.item()])
            step += 1
            if step % 200 == 0:
                say(f"  epoch {epoch} step {step % steps_per_epoch or steps_per_epoch}/{steps_per_epoch} "
                    f"loss fine bce/dice {running[0] / 200:.4f}/{running[1] / 200:.4f} "
                    f"coarse {running[2] / 200:.4f}/{running[3] / 200:.4f}")
                running[:] = 0
        model.eval()
        summary = summarize(evaluate(model, dev, None, device), core, core_names, REGIONS)
        selected = summary["fine_195_dice_macro"]
        history.append({"epoch": epoch, "seconds": round(time.time() - started), "fine_195_dice_macro": selected,
                        "fine_195_mae": summary["fine_195_mae"], "coarse_dice_macro": summary["coarse_dice_macro"]})
        say(f"epoch {epoch}: dev fine-195 Dice {selected:.4f} MAE {summary['fine_195_mae']:.5f}; "
            f"coarse Dice {summary['coarse_dice_macro']:.4f} ({history[-1]['seconds']} s)")
        if selected > best:
            best, best_epoch = selected, epoch
            torch.save({"model": model.state_dict(), "config": config, "epoch": epoch, "dev_fine_195_dice": selected,
                        "postprocess": Postprocess().as_dict()}, args.out / "head.pt")
        elif epoch - best_epoch >= args.patience:
            say(f"no dev improvement for {args.patience} epochs; stopping")
            break

    state = torch.load(args.out / "head.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    post, grid = fit_postprocess(model, dev, core, device)
    state["postprocess"] = post.as_dict()
    torch.save(state, args.out / "head.pt")
    final = summarize(evaluate(model, dev, post, device), core, core_names, REGIONS)
    (args.out / "metrics.json").write_text(json.dumps({
        "parameters": parameters, "best_epoch": best_epoch, "seed": args.seed, "train_volumes": count,
        "selection": "dev soft Dice over the 195 primary anatomies (raw probabilities)",
        "postprocess": post.as_dict(), "postprocess_grid": grid, "history": history,
        "dev": {k: v for k, v in final.items() if k != "per_anatomy"}}, indent=1) + "\n")
    say(f"best epoch {best_epoch}; postprocess {post.as_dict()}; dev after postprocess: "
        f"fine-195 Dice {final['fine_195_dice_macro']:.4f}, coarse Dice {final['coarse_dice_macro']:.4f}")


if __name__ == "__main__":
    main()
