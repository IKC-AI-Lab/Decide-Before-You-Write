"""Zero-shot chest-CT reports from the published M3D-LaMed-Phi-3-4B (external baseline, paired with our references).

Model   GoodBaiBai88/M3D-LaMed-Phi-3-4B (Bai et al., "M3D: Advancing 3D Medical Image Analysis with Multi-Modal Large
        Language Models", 2024; weights Apache-2.0, code github.com/BAAI-DCAI/M3D MIT), loaded with its own remote code
        from <RESOURCES>/M3D-LaMed-Phi-3-4B (stage 00), bfloat16, no fine-tuning.
Input   the RadGenome-ChestCT volume (valid_preprocessed/, HU, 1x1x3 mm, RAS array) laid out as M3D-Cap's C x D x H x W
        image stacks: D = axial slices superior->inferior, H = anterior->posterior, W = patient right->left
        (radiological display, as the Radiopaedia slices M3D-Cap was built from).
        M3D-Cap images are 8-bit display-windowed slices (no HU), so the HU volume is first put through a lung display
        window (L -600 / W 1500, clip [-1350, 150]); then exactly M3D's Data/process/m3d_cap_data_prepare.py:
        min-max to [0, 1], monai CropForeground (> 0), monai Resize to 32 x 256 x 256 (mode "bilinear" = trilinear).
Prompt  "<im_patch>" x 256 (proj_out_num) + "Please generate a medical report based on this image." -- the report
        prompt of M3D's caption templates (Bench/dataset/prompt_templates.py) and of its official online demo.
Decode  greedy (do_sample False, as Bench/eval/eval_caption.py), max_new_tokens 512, eos = generation_config
        (32000, 32001, 32007), decoded with skip_special_tokens, batch 1 as the official eval (the prompt is identical
        for every volume, so --batch-size > 1 needs no padding, but bf16 batched matmuls change some greedy outputs).
Env     its own environment (m3d_requirements.txt: transformers 4.42.4, monai 1.3.0 -- the remote ViT needs monai < 1.4).

Resume-safe: one json line per finished volume in --partial (done volumes are skipped); the final --out
(decode-folder generations.json) is written once every volume of the split is done and never overwritten.

CUDA_VISIBLE_DEVICES=1 $M3D_PYTHON -m src.common.baselines.m3d \
    --split valid [--limit 5] [--batch-size 1]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from monai.transforms import Compose, CropForeground, Resize
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.common import paths
from src.common.evaluation.compare_decodes import references

MODEL_ID = "GoodBaiBai88/M3D-LaMed-Phi-3-4B"
MODEL_DIR = paths.RESOURCES / "M3D-LaMed-Phi-3-4B"   # fetched by the resources stage
PROJ_OUT_NUM = 256
PROMPT = "Please generate a medical report based on this image."
WINDOW = (-1350.0, 150.0)  # lung window L -600 / W 1500
MAX_NEW_TOKENS = 512
NOTE = (f"{MODEL_ID} zero-shot (bf16, remote code). Preprocessing: RadGenome valid_preprocessed HU volume -> "
        "D x H x W = superior->inferior, anterior->posterior, right->left; lung window clip [-1350,150] HU; then M3D-Cap "
        "recipe: min-max [0,1], monai CropForeground, monai Resize 32x256x256 bilinear. Prompt: '<im_patch>'x256 + "
        f"'{PROMPT}'. Decoding: greedy, max_new_tokens {MAX_NEW_TOKENS}, batch 1, skip_special_tokens.")

CAP_TRANSFORM = Compose([CropForeground(), Resize(spatial_size=[32, 256, 256], mode="bilinear")])


def volume_index() -> dict[str, Path]:
    root = paths.data_root()
    return {p.name.removesuffix(".nii.gz"): p for folder in ("valid_preprocessed", "train_preprocessed")
            for p in (root / folder).rglob("*.nii.gz")}


def m3d_image(path: Path) -> np.ndarray:
    """RadGenome HU volume (x->R, y->A, z->S) -> M3D input, float32 1 x 32 x 256 x 256 in [0, 1]."""
    hu = np.asarray(nib.load(str(path)).dataobj, dtype=np.float32)
    image = hu.transpose(2, 1, 0)[::-1, ::-1, ::-1]           # (S->I, A->P, R->L)
    image = np.clip(image, *WINDOW)[None].copy()
    image = image - image.min()
    image = image / np.clip(image.max(), a_min=1e-8, a_max=None)
    return np.asarray(CAP_TRANSFORM(image), dtype=np.float32)


class Volumes(Dataset):
    def __init__(self, volumes: list[str], index: dict[str, Path]):
        self.volumes, self.index = volumes, index

    def __len__(self) -> int:
        return len(self.volumes)

    def __getitem__(self, i: int):
        return self.volumes[i], torch.from_numpy(m3d_image(self.index[self.volumes[i]]))


def load_done(partial: Path) -> dict[str, str]:
    done = {}
    if partial.exists():
        for line in partial.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["volume"]] = row["generated"]
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", default="valid", choices=("valid", "dev"))
    ap.add_argument("--out", type=Path, help="final generations.json (default: "
                    "<WRITER>/decodes/m3d_<split>/generations.json)")
    ap.add_argument("--partial", type=Path, help="resume jsonl (default: <WORK_ROOT>/m3d/m3d_<split>.jsonl)")
    ap.add_argument("--limit", type=int, help="generate only the first N pending volumes (smoke test)")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    run_id = f"m3d_{a.split}"
    out = a.out or paths.WRITER / "decodes" / run_id / "generations.json"
    partial = a.partial or paths.WORK_ROOT / "m3d" / f"{run_id}.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists; not overwriting")
    partial.parent.mkdir(parents=True, exist_ok=True)

    volumes, _ = references(a.split)
    index = volume_index()
    missing = [v for v in volumes if v not in index]
    if missing:
        raise SystemExit(f"{len(missing)} volumes without a NIfTI, e.g. {missing[:3]}")
    done = load_done(partial)
    pending = [v for v in volumes if v not in done][: a.limit]
    print(f"{run_id}: {len(volumes)} volumes, {len(done)} done, {len(pending)} to generate", flush=True)

    if pending:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, model_max_length=512, padding_side="right",
                                                  use_fast=False, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16,
                                                     trust_remote_code=True).cuda().eval()
        prompt_ids = tokenizer("<im_patch>" * PROJ_OUT_NUM + PROMPT, return_tensors="pt")["input_ids"].cuda()
        assert prompt_ids[0, 0] == tokenizer.bos_token_id and (prompt_ids == 32011).sum() == PROJ_OUT_NUM
        eos = set(model.generation_config.eos_token_id)
        loader = DataLoader(Volumes(pending, index), batch_size=a.batch_size, num_workers=a.workers)
        start, count = time.time(), 0
        with partial.open("a") as sink:
            for names, images in loader:
                ids = prompt_ids.expand(len(names), -1)
                generated = model.generate(images.to("cuda", torch.bfloat16), ids, max_new_tokens=MAX_NEW_TOKENS,
                                           do_sample=False, temperature=None, top_p=None, top_k=None)
                for name, seq in zip(names, generated):
                    text = " ".join(tokenizer.decode(seq, skip_special_tokens=True).split())
                    capped = not any(int(t) in eos for t in seq)
                    sink.write(json.dumps({"volume": name, "generated": text, "hit_max_new_tokens": capped}) + "\n")
                sink.flush()
                count += len(names)
                rate = (time.time() - start) / count
                print(f"{len(done) + count}/{len(volumes)}  {rate:.2f} s/volume  "
                      f"eta {rate * (len(pending) - count) / 60:.0f} min", flush=True)
        done = load_done(partial)

    if all(v in done for v in volumes):
        rows = [{"volume": v, "evidence_source": v, "generated": done[v], "narrative": done[v]} for v in volumes]
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"run_id": run_id, "split": a.split, "note": NOTE, "generations": rows}, indent=1))
        tmp.rename(out)
        print(f"wrote {out} ({len(rows)} volumes)")


if __name__ == "__main__":
    main()
