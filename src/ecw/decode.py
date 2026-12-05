"""Greedy-decode a trained writer and complete the report with the evidence.

Per volume: BioGPT narrative (greedy, KV cache), then "impression: ..." for every finding the
evidence marks present and the narrative neither stated nor denied; the casing table is
applied to that appended tail only. Output: <out>/generations.json
    {run_id, seed, arm, decoder, swap_evidence, completion, split, weights_sha256,
     generations: [{volume, evidence_source, generated, narrative}]}
(`narrative`, the text before completion, only when completion is on; `src.ecw.narrative` turns such a file
into the `--no-completion` one without decoding again.)

    torchrun --standalone --nproc_per_node=2 -m src.ecw.decode --seed 42 --split valid
    ... --split dev --swap-evidence              # evidence-swap control (derangement seed 1701)

The arm is the checkpoint's training arm (`--arm`, if given, must equal it). `--swap-evidence` needs an arm that reads the evidence.
`--no-completion` writes the raw narrative.
Completion states the findings the decision records mark present: by default the evidence the writer reads
(`--records-root`), otherwise `--decisions-root` (module ablation: the rows whose writer reads no evidence take ECC's
decisions from the probe on the vanilla encoder, `src.ablation.vanilla_head`). A vanilla image-arm writer
(`src.ablation.vanilla`) and a BioGPT writer trained `--from-volume` read the cached volumes (`--volume-root`, default
VOLUME_CACHE) instead of `--features-dir`.

`--limit N` decodes the first N volumes only (smoke test); with 2 ranks and --batch-size 16 the
batches then equal those of the full run.
"""
from __future__ import annotations

import argparse
import json
import os
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler, Subset

from src.common import paths
from src.common.reports import read_volume_list
from src.ecc.completion import complete_report, decision_row, evidence_row
from src.ecw.conditioning import EvidenceConditioningIndex
from src.ecw.data import ARMS, REPORTED_ARM, WriterDataset, collate
from src.ecw.model import BIOGPT_ID, MAX_NEW_TOKENS, MAX_REPORT_TOKENS, PREFIX_SLOTS, build_writer
from src.ecw.recase import load_table, recase
from src.common.runtime import init_process, is_main, log, sha256_file
from src.ecw.tokenizer import BioGPTTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True, help="seed of the trained writer (42, 7, 123)")
    parser.add_argument("--split", choices=("valid", "dev"), required=True)
    parser.add_argument("--arm", choices=ARMS, default=None, help="default: the checkpoint's training arm")
    parser.add_argument("--swap-evidence", action="store_true",
                        help="give each volume another volume's evidence (derangement seed 1701)")
    parser.add_argument("--no-completion", action="store_true", help="skip evidence completion and recase")
    parser.add_argument("--checkpoint", type=Path, default=None, help="default: <WRITER>/seed<seed>/model.pt")
    parser.add_argument("--name", default=None,
                        help="decode name (default: seed<seed>_<split>[_<arm> unless evidence][_swapev]); "
                             "output goes to <WRITER>/decodes/<name>")
    parser.add_argument("--recase-table", type=Path, default=paths.RECASE_TABLE)
    parser.add_argument("--phrase-bank", type=Path, default=paths.PHRASE_BANK, help="ECC phrases (src.ecc.phrases)")
    parser.add_argument("--biogpt", default=BIOGPT_ID, help="BioGPT hub id or local directory")
    parser.add_argument("--records-root", type=Path, default=None, help="default: <CT_REFINED>/<split> (CT-only evidence)")
    parser.add_argument("--decisions-root", type=Path, default=None,
                        help="records whose present global findings completion states (default: --records-root)")
    parser.add_argument("--exemplars", type=Path, default=None, help="default: <EXEMPLARS>/<split>.json")
    parser.add_argument("--features-dir", type=Path, default=None, help="default: <FEATURES>/<split>")
    parser.add_argument("--volume-root", type=Path, default=None, help="vanilla image arm: default VOLUME_CACHE")
    parser.add_argument("--volumes", type=Path, default=None, help="default: <SPLITS>/<split>_volumes.txt")
    parser.add_argument("--batch-size", type=int, default=16, help="per rank")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--num-beams", type=int, default=None, help="default: <WRITER>/decode_config.json, else 1")
    parser.add_argument("--length-penalty", type=float, default=None, help="default: <WRITER>/decode_config.json, else 1.0")
    parser.add_argument("--limit", type=int, default=None, help="decode only the first N volumes")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    args.checkpoint = args.checkpoint or paths.WRITER / f"seed{args.seed}" / "model.pt"
    args.records_root = args.records_root or paths.CT_REFINED / args.split
    args.exemplars = args.exemplars or paths.EXEMPLARS / f"{args.split}.json"
    args.features_dir = args.features_dir or paths.FEATURES / args.split
    args.volumes = args.volumes or paths.SPLITS / f"{args.split}_volumes.txt"
    chosen = json.loads(paths.DECODE_CONFIG.read_text()) if paths.DECODE_CONFIG.is_file() else {}
    args.num_beams = args.num_beams or int(chosen.get("num_beams", 1))
    args.length_penalty = args.length_penalty if args.length_penalty is not None else float(chosen.get("length_penalty", 1.0))
    return args


def trained_arm(payload: dict) -> str:
    """Training arm stored in a checkpoint."""
    return payload["args"]["arm"]


def writer_tokenizer(checkpoint: Path, biogpt: str):
    """The tokenizer every writer is trained with (BioGPT BPE, for every decoder)."""
    return BioGPTTokenizer(biogpt, MAX_REPORT_TOKENS, PREFIX_SLOTS)


def volume_encoder(stored: dict) -> bool | str:
    """False, True (the vanilla 3D ViT) or "resnet" (src.ablation.v1base), as the checkpoint's writer was trained."""
    if not from_volume(stored):
        return False
    return "resnet" if stored.get("volume_encoder") == "resnet" else True


def from_volume(stored: dict) -> bool:
    """Whether a checkpoint's writer was trained with its own volume encoder (`src.ecw.train --from-volume`)."""
    return str(stored.get("from_volume", False)) == "True"


def load_writer(checkpoint: Path, index: EvidenceConditioningIndex, tokenizer: BioGPTTokenizer, biogpt: str,
                visual_shape: tuple[int, int], device: torch.device, max_new_tokens: int,
                arm: str | None = None):
    """Writer weights from `checkpoint`, checked against the tokenizer vocabulary, the evidence slot order
    and, if `arm` is given, the training arm. `visual_shape` is (tokens, dim) of the image features.
    The returned model's `arm` and `decoder` are those of the training run."""
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    trained = trained_arm(payload)
    if arm is not None and arm != trained:
        raise SystemExit(f"--arm {arm} does not match the checkpoint's training arm {trained}")
    decoder = payload.get("args", {}).get("decoder", "biogpt")
    model = build_writer(decoder, index, visual_shape[1], visual_shape[0], biogpt, pretrained=False,
                         arm=trained, volume_encoder=volume_encoder(payload.get("args", {}))).to(device)
    model.arm, model.decoder = trained, decoder
    model.check_position_budget(MAX_REPORT_TOKENS, max_new_tokens)
    if list(payload["vocabulary"]) != list(tokenizer.itos):
        raise SystemExit("checkpoint vocabulary differs from the tokenizer")
    if "slots" in payload and list(payload["slots"]) != list(index.record_ids):
        raise SystemExit("checkpoint evidence slot order differs from the records manifest")
    model.load_state_dict(payload["model"], strict=True)
    return model.eval()


def decode_rows(model, loader, dataset: WriterDataset, tokenizer: BioGPTTokenizer, table: dict,
                max_new_tokens: int, device: torch.device, complete: bool = True, bank: dict | None = None,
                num_beams: int = 1, length_penalty: float = 1.0, decisions: Path | None = None) -> list[dict]:
    """Greedy narrative (+ evidence completion and the narrative itself unless `complete` is False) per volume;
    completion reads the present findings of `decisions` (records root) if given, else of the writer's evidence."""
    rows = []
    for batch in loader:
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        seed = batch["input_ids"][:, :tokenizer.prefix_length]
        with torch.autocast(device.type, dtype=torch.bfloat16):
            generated = model.generate(batch, tokenizer.eos_id, max_new_tokens, seed, num_beams, length_penalty)
        for row, volume in enumerate(batch["volume_id"]):
            narrative = tokenizer.decode(generated[row].tolist())
            if not getattr(tokenizer, "cased", True):
                narrative = recase(narrative, table)
            item = {"volume": volume, "evidence_source": batch["evidence_source"][row], "generated": narrative}
            if complete:
                present = (decision_row(decisions, batch["evidence_source"][row]) if decisions is not None else
                           evidence_row(batch["evidence_state"][row], dataset.global_findings, dataset.global_slots))
                item["generated"] = complete_report(narrative, present, table, bank)
                item["narrative"] = narrative
            rows.append(item)
    return rows


def main() -> int:
    args = parse_args()
    device, _ = init_process(timeout_hours=8)
    table = load_table(args.recase_table)
    from src.ecc.phrases import load_bank
    bank = load_bank(args.phrase_bank) if not args.no_completion else None

    index = EvidenceConditioningIndex(args.records_root)
    volumes = [v.removesuffix(".nii.gz") for v in read_volume_list(args.volumes)]
    volumes = [v for v in volumes if (args.records_root / f"{v}.jsonl").is_file()]
    tokenizer = writer_tokenizer(args.checkpoint, args.biogpt)

    stored = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)["args"]
    if (stored.get("decoder") == "vanilla" and stored.get("arm") == "image") or from_volume(stored):
        args.volume_root = args.volume_root or paths.VOLUME_CACHE
    probe = (torch.zeros(0, 0) if args.volume_root is not None else
             torch.load(args.features_dir / f"{volumes[0]}.nii.gz.pt", map_location="cpu", weights_only=True)["a_vis_seq"])
    model = load_writer(args.checkpoint, index, tokenizer, args.biogpt, (int(probe.shape[0]), int(probe.shape[1])),
                        device, args.max_new_tokens, args.arm)
    arm = model.arm
    name = args.name or (f"seed{args.seed}_{args.split}" + ("" if arm == REPORTED_ARM else f"_{arm}")
                         + ("" if model.decoder == "biogpt" else f"_{model.decoder}")
                         + ("_swapev" if args.swap_evidence else ""))
    output_dir = args.output_dir or paths.WRITER / "decodes" / name
    # Built over the full list so the swap derangement does not depend on --limit.
    from src.edm.evidence import aux
    from src.ecw import retrieval
    dataset = WriterDataset(volumes, index, args.features_dir, tokenizer, arm, swap_evidence=args.swap_evidence,
                            mined=aux.load_present(args.split), exemplars=retrieval.load_file(args.exemplars),
                            volume_root=args.volume_root)
    subset = Subset(dataset, range(min(args.limit or len(dataset), len(dataset))))
    sampler = (DistributedSampler(subset, shuffle=False, drop_last=False) if dist.is_initialized() else None)
    loader = DataLoader(subset, batch_size=args.batch_size, shuffle=False, sampler=sampler,
                        num_workers=4, pin_memory=True,
                        collate_fn=partial(collate, pad_id=tokenizer.pad_id,
                                           prefix_length=tokenizer.prefix_length))

    log(f"{name}: arm={arm} decoder={model.decoder} swap_evidence={args.swap_evidence} completion={not args.no_completion} "
        f"volumes={len(subset)} checkpoint={args.checkpoint}")
    decisions = args.decisions_root if args.decisions_root not in (None, args.records_root) else None
    rows = decode_rows(model, loader, dataset, tokenizer, table, args.max_new_tokens, device,
                       not args.no_completion, bank, args.num_beams, args.length_penalty, decisions)

    if dist.is_initialized():                 # the sampler pads with repeats; keep the first of each volume
        buckets = [None] * dist.get_world_size()
        dist.all_gather_object(buckets, rows)
        rows = [row for bucket in buckets for row in bucket]
    first = {}
    for row in rows:
        first.setdefault(row["volume"], row)
    rows = [first[v] for v in volumes if v in first]

    if is_main():
        output_dir.mkdir(parents=True, exist_ok=True)
        target = output_dir / "generations.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps({
            "run_id": name, "seed": args.seed, "arm": arm, "decoder": model.decoder,
            "swap_evidence": args.swap_evidence,
            "completion": not args.no_completion, "split": args.split, "records_root": str(args.records_root),
            "decisions_root": str(args.decisions_root or args.records_root),
            "num_beams": args.num_beams, "length_penalty": args.length_penalty,
            "weights_sha256": sha256_file(args.checkpoint), "generations": rows}, indent=1) + "\n")
        os.replace(temporary, target)
        log(f"wrote {len(rows)} generations to {target} ({len({r['generated'] for r in rows})} distinct)")
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
