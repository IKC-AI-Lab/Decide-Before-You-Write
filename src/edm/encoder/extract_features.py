"""Export frozen 3D encoder stage-4 features per volume for the report writer.

Reads the cached volumes and the 3D encoder checkpoint; writes <output-root>/<volume>.nii.gz.pt =
{a_vis_seq: 864x512 fp16 (the 12x12x6 grid flattened to tokens), a_vis: 512 fp16 (their mean), volume_name}
plus manifest.json. Existing files are skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from src.common import paths
from src.edm.encoder.model import EncoderModel

STAGE = 4
TOKENS, DIM = 864, 512


def load_encoder(checkpoint: Path, device: torch.device) -> tuple[EncoderModel, dict]:
    """Frozen 3D encoder in eval mode, and the checkpoint payload."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = EncoderModel(labels=len(saved["columns"]))
    model.load_state_dict(saved["model"])
    return model.to(device).eval(), saved


@torch.no_grad()
def encode_stages(model: EncoderModel, volumes: torch.Tensor) -> list[torch.Tensor]:
    """Encoder stages (bfloat16 autocast) of a (B, 192, 192, 96) cache batch, as float32."""
    with torch.autocast(volumes.device.type, dtype=torch.bfloat16):
        stages = model.encoder(volumes[:, None])
    return [stage.float() for stage in stages]


def stage_tokens(features: torch.Tensor) -> torch.Tensor:
    """(B, C, D, H, W) -> (B, tokens, C), tokens in flattened grid order."""
    return features.flatten(2).transpose(1, 2).contiguous()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", required=True, choices=("train", "dev", "valid"))
    parser.add_argument("--checkpoint", type=Path, default=paths.ENCODER_CKPT)
    parser.add_argument("--cache-root", type=Path, default=paths.VOLUME_CACHE)
    parser.add_argument("--volumes", type=Path, help="default: <splits>/<split>_volumes.txt")
    parser.add_argument("--output-root", type=Path, help="default: <features>/<split>")
    parser.add_argument("--run-id", help="default: features_stage4_<split>")
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    volumes_file = args.volumes or paths.SPLITS / f"{args.split}_volumes.txt"
    output_root = args.output_root or paths.FEATURES / args.split
    device = torch.device("cuda")

    model, saved = load_encoder(args.checkpoint, device)
    print(f"encoder from {args.checkpoint} (epoch {saved.get('epoch')}, "
          f"macro-AUROC {saved.get('best_macro_auroc')})", flush=True)

    names = [line.strip().removesuffix(".nii.gz") for line in volumes_file.read_text().splitlines() if line.strip()]
    names = [v for v in names if (args.cache_root / f"{v}.npy").is_file()]
    output_root.mkdir(parents=True, exist_ok=True)
    print(f"{len(names)} volumes cached", flush=True)

    written = skipped = 0
    batch: list[np.ndarray] = []
    batch_names: list[str] = []

    def flush() -> None:
        nonlocal written
        if not batch:
            return
        features = encode_stages(model, torch.from_numpy(np.stack(batch)).to(device))[STAGE]
        flat = stage_tokens(features)
        pooled = features.mean((2, 3, 4))
        for position, volume in enumerate(batch_names):
            if tuple(flat[position].shape) != (TOKENS, DIM):
                raise SystemExit(f"{volume}: stage {STAGE} gave {tuple(flat[position].shape)}, "
                                 f"expected ({TOKENS}, {DIM})")
            target = output_root / f"{volume}.nii.gz.pt"
            temporary = target.with_suffix(".pt.tmp")
            torch.save({"a_vis_seq": flat[position].half().cpu(), "a_vis": pooled[position].half().cpu(),
                        "volume_name": volume}, temporary)
            os.replace(temporary, target)
            written += 1
        batch.clear()
        batch_names.clear()

    for volume in names:
        if (output_root / f"{volume}.nii.gz.pt").is_file():
            skipped += 1
            continue
        batch.append(np.load(args.cache_root / f"{volume}.npy").astype(np.float32))
        batch_names.append(volume)
        if len(batch) == args.batch:
            flush()
            if written % 2000 == 0:
                print(f"  {written}/{len(names)}", flush=True)
    flush()

    (output_root / "manifest.json").write_text(json.dumps({
        "schema_version": "volume-features/1.0", "run_id": args.run_id or f"features_stage4_{args.split}",
        "encoder_checkpoint": str(args.checkpoint), "encoder_sha256": sha256(args.checkpoint),
        "encoder_epoch": saved.get("epoch"), "encoder_macro_auroc": saved.get("best_macro_auroc"),
        "stage": STAGE, "tokens": TOKENS, "dim": DIM, "volumes_written": written,
        "volumes_skipped_existing": skipped, "volumes_in_list": len(names),
        "written_at": datetime.now(timezone.utc).isoformat()}, indent=2) + "\n")
    print(f"wrote {written}, skipped {skipped} already present")


if __name__ == "__main__":
    main()
