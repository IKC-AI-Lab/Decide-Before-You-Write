"""Cache the 3D encoder features and mask targets of a split as memmapped .npy files for the anatomy head.

Writes <features>/<split>/: names.txt, stage3 (N,256,24,24,12) and stage4 (N,512,12,12,6) float16 3D encoder features,
fine (N,210,24,24,12) and coarse (N,10,12,12,6) float16 occupancy targets, fine_available / coarse_available bool.
Rows are independent: create the files once (--init-only), then run one process per GPU with --shard k --shards n.
A shard resumes from its progress file.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.common import paths
from src.common.reports import read_volume_list
from src.edm.encoder.extract_features import encode_stages, load_encoder

SHAPES = {"stage3": (256, 24, 24, 12), "stage4": (512, 12, 12, 6), "fine": (210, 24, 24, 12),
          "coarse": (10, 12, 12, 6), "fine_available": (210,), "coarse_available": (10,)}
DTYPES = {"fine_available": np.bool_, "coarse_available": np.bool_}


def open_array(root: Path, name: str, rows: int | None = None, mode: str = "r") -> np.ndarray:
    """Memmap of one array; `rows` creates it (mode 'w+')."""
    target = root / f"{name}.npy"
    if rows is not None:
        return np.lib.format.open_memmap(target, mode="w+", dtype=DTYPES.get(name, np.float16),
                                         shape=(rows, *SHAPES[name]))
    return np.load(target, mmap_mode=mode)


def read_names(root: Path) -> list[str]:
    return (root / "names.txt").read_text().split()


def usable(split: str, volume_root: Path, fine_root: Path, coarse_root: Path) -> list[str]:
    names = [v.removesuffix(".nii.gz") for v in read_volume_list(paths.SPLITS / f"{split}_volumes.txt")]
    return [v for v in names if (volume_root / f"{v}.npy").is_file() and (fine_root / f"{v}.npz").is_file()
            and (coarse_root / f"{v}.npz").is_file()]


class Rows(Dataset):
    def __init__(self, names: list[str], rows: list[int], volume_root: Path, fine_root: Path, coarse_root: Path):
        self.names, self.rows = names, rows
        self.volume_root, self.fine_root, self.coarse_root = volume_root, fine_root, coarse_root

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, position: int):
        row = self.rows[position]
        name = self.names[row]
        volume = np.load(self.volume_root / f"{name}.npy", allow_pickle=False).astype(np.float32)
        with np.load(self.fine_root / f"{name}.npz", allow_pickle=False) as fine:
            fine_masks, fine_available = fine["masks"], fine["available"]
        with np.load(self.coarse_root / f"{name}.npz", allow_pickle=False) as coarse:
            coarse_masks, coarse_available = coarse["masks"], coarse["available"]
        return row, volume, fine_masks, fine_available, coarse_masks, coarse_available


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", required=True, choices=("train", "dev", "valid"))
    parser.add_argument("--checkpoint", type=Path, default=paths.ENCODER_CKPT)
    parser.add_argument("--volume-root", type=Path, default=paths.VOLUME_CACHE)
    parser.add_argument("--fine-root", type=Path, default=paths.FINE_MASKS)
    parser.add_argument("--coarse-root", type=Path, default=paths.COARSE_MASKS)
    parser.add_argument("--output-root", type=Path, help="default: <ANATOMY_FEATURES>/<split>")
    parser.add_argument("--init-only", action="store_true", help="create the arrays and exit")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    root = (args.output_root or paths.ANATOMY_FEATURES / args.split)
    root.mkdir(parents=True, exist_ok=True)

    if args.init_only:
        names = usable(args.split, args.volume_root, args.fine_root, args.coarse_root)
        (root / "names.txt").write_text("\n".join(names) + "\n")
        for name in SHAPES:
            open_array(root, name, rows=len(names))
        print(f"{args.split}: {len(names)} volumes", flush=True)
        return

    names = read_names(root)
    device = torch.device("cuda")
    model, _ = load_encoder(args.checkpoint, device)
    arrays = {name: open_array(root, name, mode="r+") for name in SHAPES}
    progress = root / f"progress_{args.shard}of{args.shards}.txt"
    rows = list(range(args.shard, len(names), args.shards))
    start = int(progress.read_text()) if progress.is_file() else 0
    print(f"shard {args.shard}/{args.shards}: {len(rows)} rows, resuming at {start}", flush=True)
    loader = DataLoader(Rows(names, rows[start:], args.volume_root, args.fine_root, args.coarse_root),
                        batch_size=args.batch, shuffle=False, num_workers=args.workers)
    done = start
    for row, volume, fine, fine_available, coarse, coarse_available in loader:
        stages = encode_stages(model, volume.to(device))
        index = row.numpy()
        # Rows of a shard are not contiguous; assign them one by one.
        for slot, target in enumerate(index):
            arrays["stage3"][target] = stages[3][slot].half().cpu().numpy()
            arrays["stage4"][target] = stages[4][slot].half().cpu().numpy()
            arrays["fine"][target] = fine[slot].numpy()
            arrays["coarse"][target] = coarse[slot].numpy()
            arrays["fine_available"][target] = fine_available[slot].numpy()
            arrays["coarse_available"][target] = coarse_available[slot].numpy()
        done += len(index)
        if (done // args.batch) % 50 == 0:
            for array in arrays.values():
                array.flush()
            progress.write_text(str(done))
            print(f"  {done}/{len(rows)}", flush=True)
    for array in arrays.values():
        array.flush()
    progress.write_text(str(done))
    print(f"shard {args.shard} done: {done}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
