"""Predict mask caches with the anatomy head and score them against the ground-truth caches.

    python -m src.edm.anatomy.predict --split dev --evaluate     # metrics -> <out>/metrics_<split>.json
    python -m src.edm.anatomy.predict --split valid              # mask caches only

Reads the cached features of src.edm.anatomy.precompute. Writes <masks>/region_fine_masks_24x24x12/<volume>.npz
and <masks>/region_coarse_masks_12x12x6/<volume>.npz in the layout of the ground-truth caches (float16 `masks`,
bool `available`), so evidence export takes them through --mask-root unchanged.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from src.common import paths
from src.edm.anatomy import precompute
from src.edm.anatomy.model import Postprocess, load_head, predict_masks
from src.edm.data import read_inventory


MATERIAL_MASS = 0.5  # summed occupancy (in 24x24x12 cells) above which an anatomy counts as clearly present


def soft_dice(prediction: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per (sample, channel) soft Dice and the validity flag (target not empty)."""
    p, t = prediction.flatten(2), target.flatten(2)
    dice = (2 * (p * t).sum(-1) + 1e-6) / (p.sum(-1) + t.sum(-1) + 1e-6)
    return dice, t.sum(-1) > 0


class Features:
    """Memmapped split features; `batches` yields (rows, stage3, stage4) on the device."""

    def __init__(self, split: str, root: Path | None = None) -> None:
        self.root = root or paths.ANATOMY_FEATURES / split
        self.names = precompute.read_names(self.root)
        self.arrays = {n: precompute.open_array(self.root, n) for n in precompute.SHAPES}

    def batch(self, rows: np.ndarray, device: torch.device, names: tuple[str, ...]) -> dict[str, torch.Tensor]:
        rows = np.sort(rows)
        return {n: torch.from_numpy(np.ascontiguousarray(self.arrays[n][rows])).to(device) for n in names}


@torch.no_grad()
def evaluate(model, data: Features, post: Postprocess | None, device: torch.device, batch: int = 16) -> dict:
    """Per-channel soft Dice (over volumes whose target is non-empty), MAE and availability agreement.

    `post=None` scores the raw probabilities (availability is then not scored)."""
    fine_sum, fine_count = np.zeros(210), np.zeros(210)
    coarse_sum, coarse_count = np.zeros(10), np.zeros(10)
    fine_mae, coarse_mae = np.zeros(210), np.zeros(10)
    agree = {name: np.zeros(210) for name in ("fine_any", "fine_flag", "material", "material_found", "empty", "empty_kept")}
    agree["coarse"] = np.zeros(10)
    count = 0
    for start in range(0, len(data.names), batch):
        rows = np.arange(start, min(start + batch, len(data.names)))
        item = data.batch(rows, device, ("stage3", "stage4", "fine", "coarse", "fine_available", "coarse_available"))
        if post is None:
            with torch.autocast(device.type, dtype=torch.bfloat16):
                fine, coarse = model(item["stage3"].float(), item["stage4"].float())
            fine, coarse = fine.float().sigmoid(), coarse.float().sigmoid()
        else:
            out = predict_masks(model, item["stage3"].float(), item["stage4"].float(), post)
            fine, coarse = out["fine"], out["coarse"]
        fine_target, coarse_target = item["fine"].float(), item["coarse"].float()
        for prediction, target, total, number, mae in ((fine, fine_target, fine_sum, fine_count, fine_mae),
                                                       (coarse, coarse_target, coarse_sum, coarse_count, coarse_mae)):
            dice, valid = soft_dice(prediction, target)
            total += (dice * valid).sum(0).cpu().numpy()
            number += valid.sum(0).cpu().numpy()
            mae += (prediction - target).abs().flatten(2).mean(-1).sum(0).cpu().numpy()
        if post is not None:
            out_available = out["fine_available"]
            present = fine_target.flatten(2).amax(-1) > 0
            material = fine_target.flatten(2).sum(-1) >= MATERIAL_MASS
            agree["fine_any"] += (out_available == present).sum(0).cpu().numpy()
            agree["material"] += material.sum(0).cpu().numpy()
            agree["material_found"] += (material & out_available).sum(0).cpu().numpy()
            agree["empty"] += (~present).sum(0).cpu().numpy()
            agree["empty_kept"] += (~present & out_available).sum(0).cpu().numpy()
            agree["fine_flag"] += (out_available == item["fine_available"]).sum(0).cpu().numpy()
            agree["coarse"] += (out["coarse_available"] == item["coarse_available"]).sum(0).cpu().numpy()
        count += len(rows)
    result = {"volumes": count,
              "fine_dice": fine_sum / np.maximum(fine_count, 1), "fine_dice_volumes": fine_count,
              "coarse_dice": coarse_sum / np.maximum(coarse_count, 1), "coarse_dice_volumes": coarse_count,
              "fine_mae": fine_mae / count, "coarse_mae": coarse_mae / count}
    if post is not None:
        result["count"] = {k: agree[k] for k in ("material", "material_found", "empty", "empty_kept")}
        result.update({k: v / count for k, v in agree.items()})
    return result


def summarize(result: dict, core: list[int], core_names: list[str], regions: tuple[str, ...]) -> dict:
    """Headline numbers and per-anatomy tables from `evaluate` (channels with no valid volume are skipped).
    `core` are the channel indices of the 195 primary anatomies, `core_names` their names."""
    names = dict(zip(core, core_names))
    seen = result["fine_dice_volumes"] > 0
    keep = [c for c in core if seen[c]]
    rows = sorted(({"anatomy": names[c], "dice": float(result["fine_dice"][c]), "mae": float(result["fine_mae"][c]),
                    "volumes": int(result["fine_dice_volumes"][c])} for c in keep), key=lambda r: r["dice"])
    summary = {
        "volumes": result["volumes"],
        "fine_195_dice_macro": float(np.mean([result["fine_dice"][c] for c in keep])),
        "fine_195_dice_micro": float(sum(result["fine_dice"][c] * result["fine_dice_volumes"][c] for c in keep)
                                     / sum(result["fine_dice_volumes"][c] for c in keep)),
        "fine_195_mae": float(np.mean([result["fine_mae"][c] for c in core])),
        "coarse_dice_macro": float(np.mean(result["coarse_dice"])), "coarse_mae": float(np.mean(result["coarse_mae"])),
        "coarse": {r: {"dice": float(result["coarse_dice"][i]), "mae": float(result["coarse_mae"][i])}
                   for i, r in enumerate(regions)},
        "worst_10": rows[:10], "best_10": rows[-10:][::-1], "per_anatomy": rows,
    }
    if "fine_any" in result:
        summary["availability"] = {
            "fine_195_accuracy_vs_any_mask": float(np.mean(result["fine_any"][core])),
            "fine_195_accuracy_vs_available_flag": float(np.mean(result["fine_flag"][core])),
            "coarse_accuracy": float(np.mean(result["coarse"])),
            "fine_195_recall_when_mass_ge_0.5": float(result["count"]["material_found"][core].sum()
                                                      / max(result["count"]["material"][core].sum(), 1)),
            "fine_195_empty_flagged_available": float(result["count"]["empty_kept"][core].sum()
                                                      / max(result["count"]["empty"][core].sum(), 1)),
            "fine_195_worst_vs_any_mask": sorted(({"anatomy": names[c], "accuracy": float(result["fine_any"][c])}
                                                  for c in core), key=lambda r: r["accuracy"])[:10]}
    return summary


def write_caches(model, post: Postprocess, data: Features, fine_root: Path, coarse_root: Path,
                 device: torch.device, batch: int = 16) -> None:
    for root in (fine_root, coarse_root):
        root.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(data.names), batch):
        rows = np.arange(start, min(start + batch, len(data.names)))
        item = data.batch(rows, device, ("stage3", "stage4"))
        out = predict_masks(model, item["stage3"].float(), item["stage4"].float(), post)
        arrays = {k: v.cpu().numpy() for k, v in out.items()}
        for slot, row in enumerate(rows):
            for root, key in ((fine_root, "fine"), (coarse_root, "coarse")):
                target = root / f"{data.names[row]}.npz"
                temporary = target.with_suffix(".npz.tmp")
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream, masks=arrays[key][slot].astype(np.float16),
                                        available=arrays[f"{key}_available"][slot])
                os.replace(temporary, target)


def main() -> None:
    from src.common.data.masks import REGIONS
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", required=True, choices=("train", "dev", "valid"))
    parser.add_argument("--head", type=Path, default=paths.ANATOMY_HEAD)
    parser.add_argument("--features", type=Path, help="default: <ANATOMY_FEATURES>/<split>")
    parser.add_argument("--masks", type=Path, default=paths.ANATOMY / "masks", help="cache root to write")
    parser.add_argument("--no-write", action="store_true", help="skip the mask caches")
    parser.add_argument("--evaluate", action="store_true", help="score against the stored targets")
    parser.add_argument("--inventory", type=Path, default=paths.ANATOMY_INVENTORY)
    parser.add_argument("--out", type=Path, help="metrics directory; default: next to the head")
    args = parser.parse_args()
    device = torch.device("cuda")
    model, post, _ = load_head(args.head, device)
    data = Features(args.split, args.features)
    if not args.no_write:
        write_caches(model, post, data, args.masks / "region_fine_masks_24x24x12",
                     args.masks / "region_coarse_masks_12x12x6", device)
        print(f"wrote {len(data.names)} {args.split} volumes to {args.masks}", flush=True)
    if args.evaluate:
        core, names = read_inventory(args.inventory)
        summary = summarize(evaluate(model, data, post, device), core, names, REGIONS)
        out = args.out or args.head.parent
        out.mkdir(parents=True, exist_ok=True)
        (out / f"metrics_{args.split}.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(json.dumps({k: v for k, v in summary.items() if k not in ("per_anatomy", "best_10")}, indent=1))


if __name__ == "__main__":
    main()
