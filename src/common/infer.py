"""One CT in, one report out.

    python -m src.common.infer --ct <volume.nii.gz> --out <dir> [--seed 42] [--explain [--rag]] [--raw [--metadata <csv>]]
                          [--warmup <volume.nii.gz>]

The CT is the only input. `--ct` is a RadGenome-style preprocessed NIfTI (`--raw`: a raw CT-RATE NIfTI, preprocessed
first; `--metadata` only supplies the series' own DICOM rescale and spacing when the NIfTI header lacks them). The
anatomy masks are predicted from the CT by the anatomy head (`ANATOMY_HEAD`, stage 09). Every stage is the batch
pipeline's own code: the 3D encoder features, the anatomy
readout evidence, calibrator and decisions, refinement, BioGPT greedy decoding (conditioned on the refined records),
then the three-way decision rule (src.ecc.decision_rule, thresholds DECISION_THRESHOLDS or --thresholds: unknown global
findings in copies of the decision and refined records) and ECC as in the final system: the override filter of the
draft against the refined decisions (sentences on unknown findings dropped), completion from the decision records
with unknown findings silenced, and the consensus edit with the no-numbers rule (no neighbour sentence with a digit,
none on an unknown finding; `src.ecc.consensus`, with the setting chosen on dev; skipped when it has not been fitted);
the intermediate files use the batch pipeline's formats.

Writes <out>/report.txt, evidence.jsonl (the 25 refined records with the rule), timing.json, intermediate/ (features,
records, masks, evidence/ = the unrefined decision records, rule/{decisions,refined}/ = both with the rule,
narrative.txt = the writer's draft, written.txt = the checked and completed report before the consensus edit) and,
with --explain, explanation.{json,md};
--rag adds the LLM-written GEM explanation (explanation.rag.md, the `rag` record in explanation.json; needs
CTERG_LLM_BASE_URL, CTERG_LLM_API_KEY, optional CTERG_LLM_MODEL; thinking level --reasoning-effort, see src.gem.rag). Several `--ct` write to <out>/<volume>/ each.
timing.json holds each stage's seconds and the time since the CT was given at the end of each stage (`elapsed`), with
the moments the report and the GEM report are ready (`ready_seconds`). `--warmup` first runs one CT that is not
written out, so the timed CTs see a running system (models, writer and GPU kernels loaded), as a deployed service does.
"""
from __future__ import annotations

import argparse
import copy
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.common import paths
from src.common.data import ctrate_raw, masks as mask_tools, volume_cache
from src.edm.data import primary_masks, read_inventory
from src.edm.export_evidence import load_decisions, published_pairs, record_provenance, volume_records
from src.edm.inference import file_sha256, load_readout, run_batch
from src.edm.encoder.extract_features import encode_stages, load_encoder, stage_tokens
from src.edm.evidence.refine import apply_ridge, feature_row, load_refiner, refine_records
from src.ecw.conditioning import EvidenceConditioningIndex
from src.ecw.data import WriterDataset, collate
from src.ecw.decode import decode_rows, load_writer
from src.ecw.model import BIOGPT_ID, MAX_NEW_TOKENS, MAX_REPORT_TOKENS, PREFIX_SLOTS
from src.ecw.recase import load_table
from src.ecw.tokenizer import BioGPTTokenizer

MIN_SUPPORT = 50  # as at export (stage 11)
RUN_ID = "evidence_refine"


def load_cache_volume(ct: Path, raw: bool, metadata: Path | None) -> np.ndarray:
    """The 192x192x96 float16 cache tensor of a CT."""
    if raw:
        return volume_cache.to_cache(ctrate_raw.preprocess(ct, metadata))
    return volume_cache.resample(ct)


def save_predicted_masks(root: Path, name: str, out: dict[str, torch.Tensor]) -> None:
    for folder, key in (("region_fine_masks_24x24x12", "fine"), ("region_coarse_masks_12x12x6", "coarse")):
        (root / folder).mkdir(parents=True, exist_ok=True)
        mask_tools.save_npz(root / folder / f"{name}.npz", out[key][0].cpu().numpy().astype(np.float16),
                            out[f"{key}_available"][0].cpu().numpy())


class Pipeline:
    """The loaded models of the report system; `run` takes one CT through every stage."""

    def __init__(self, seed: int, device: torch.device, head: Path, inventory: Path,
                 thresholds: Path = paths.DECISION_THRESHOLDS) -> None:
        started = time.time()
        self.thresholds = json.loads(Path(thresholds).read_text())["thresholds"]
        self.device, self.seed, self.inventory = device, seed, inventory
        self.encoder_model, _ = load_encoder(paths.ENCODER_CKPT, device)
        self.calibrator = json.loads(paths.CALIBRATOR.read_text())
        self.columns = self.calibrator["labels"]
        self.mask_indices, self.anatomies = read_inventory(inventory)
        self.readout, _ = load_readout(paths.READOUT_CKPT, len(self.columns), len(self.mask_indices), device)
        self.decisions = load_decisions(paths.DECISIONS, MIN_SUPPORT)
        self.provenance = record_provenance(file_sha256(paths.READOUT_CKPT), RUN_ID)
        self.refiner = load_refiner(paths.REFINER)
        self.table = load_table(paths.RECASE_TABLE)
        from src.ecc.phrases import load_bank
        self.bank = load_bank(paths.PHRASE_BANK)
        self.tokenizer = BioGPTTokenizer(BIOGPT_ID, MAX_REPORT_TOKENS, PREFIX_SLOTS)
        if not head.is_file():
            raise SystemExit(f"{head} not found: train the anatomy head (scripts/09_train_anatomy_head.sh)")
        from src.edm.anatomy.model import load_head
        self.head = load_head(head, device)[:2]
        self.writer = None
        self.load_seconds = round(time.time() - started, 3)   # once per process; the writer loads with the first CT

    def manifests(self) -> tuple[dict, dict]:
        """Evidence manifests the writer and the explanation read: (the anatomy readout export, refined)."""
        d = self.decisions
        base = {"state": "complete", "global_thresholds": d["global_thresholds"],
                "region_thresholds": d["region_thresholds"],
                "region_published_pairs": published_pairs(d["publishable"], d["support"], d["negatives"],
                                                          self.anatomies, self.columns)}
        cuts = dict(zip(self.refiner[0]["labels"], self.refiner[4]))
        refined = {**base, "global_thresholds": {f: cuts[f] for f in base["global_thresholds"]},
                   "refinement": {"inputs": "18 calibrated evidence probabilities + pooled image features"}}
        return base, refined

    def run(self, ct: Path, out: Path, raw: bool = False, metadata: Path | None = None,
            explain: bool = False, rag: bool = False, llm_options: dict | None = None) -> dict:
        name = ct.name.removesuffix(".nii.gz")
        work = out / "intermediate"
        timing: dict[str, float] = {}
        elapsed: dict[str, float] = {}   # seconds since the CT was given, at the end of each stage
        warm = self.writer is not None
        start = mark = time.time()

        def lap(stage: str) -> None:
            nonlocal mark
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            now = time.time()
            timing[stage], elapsed[stage] = round(now - mark, 3), round(now - start, 3)
            mark = now

        cached = load_cache_volume(ct, raw, metadata)
        volume = torch.from_numpy(cached.astype(np.float32))[None].to(self.device)
        lap("preprocess")

        stages = encode_stages(self.encoder_model, volume)
        tokens = stage_tokens(stages[4])[0].half().cpu()
        features = work / "features"
        features.mkdir(parents=True, exist_ok=True)
        torch.save({"a_vis_seq": tokens, "a_vis": stages[4].mean((2, 3, 4))[0].half().cpu(), "volume_name": name},
                   features / f"{name}.nii.gz.pt")
        lap("encoder")

        from src.edm.anatomy.model import predict_masks
        predicted = predict_masks(self.head[0], stages[3], stages[4], self.head[1])
        save_predicted_masks(work / "masks", name, predicted)
        fine = predicted["fine"][0].cpu().numpy().astype(np.float16)   # as stored in a mask cache
        masks, available = primary_masks(fine, self.mask_indices)
        lap("masks")

        output = run_batch(self.readout, volume[:, None], torch.from_numpy(masks)[None], torch.from_numpy(available)[None],
                           self.device)
        records = volume_records(name, output["main"][0].float().cpu().numpy(), output["cells"][0].float().cpu().numpy(),
                                 available, columns=self.columns, anatomies=self.anatomies,
                                 mask_indices=self.mask_indices, calibrator=self.calibrator,
                                 decisions=self.decisions, provenance=self.provenance,
                                 mask_name="region_fine_masks_24x24x12")
        lap("evidence")

        _, weights, mean, std, cuts = self.refiner
        scores = apply_ridge(weights, (feature_row(records, tokens)[None] - mean) / std)[0]
        refined = refine_records(copy.deepcopy(records), scores, cuts, RUN_ID)   # refine_records rewrites its rows
        evidence_manifest, refined_manifest = self.manifests()
        refined_dir = work / "refined"
        refined_dir.mkdir(parents=True, exist_ok=True)
        (refined_dir / "manifest.json").write_text(json.dumps(refined_manifest, indent=1) + "\n")
        lines = "".join(json.dumps(r) + "\n" for r in refined)
        (refined_dir / f"{name}.jsonl").write_text(lines)
        (out / "evidence.jsonl").write_text(lines)
        evidence_dir = work / "evidence"           # the unrefined decisions (CT_EVIDENCE in the batch pipeline)
        evidence_dir.mkdir(parents=True, exist_ok=True)
        (evidence_dir / "manifest.json").write_text(json.dumps(evidence_manifest, indent=1) + "\n")
        (evidence_dir / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        lap("refine")

        # three-way decision rule (src.ecc.decision_rule): unknown global findings in copies of both record sets
        from src.ecc.decision_rule import mark_unknown, unknown_of
        unknown = unknown_of(records, self.thresholds)
        rule_records = mark_unknown(copy.deepcopy(records), unknown)
        rule_refined = mark_unknown(copy.deepcopy(refined), unknown)
        rule_decisions_dir, rule_refined_dir = work / "rule" / "decisions", work / "rule" / "refined"
        for folder, rows, manifest in ((rule_decisions_dir, rule_records, evidence_manifest), (rule_refined_dir, rule_refined, refined_manifest)):
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
            (folder / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (out / "evidence.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rule_refined))
        lap("rule")

        index = EvidenceConditioningIndex(refined_dir)
        if self.writer is None:
            self.writer = load_writer(paths.WRITER / f"seed{self.seed}" / "model.pt", index, self.tokenizer,
                                      BIOGPT_ID, (tokens.shape[0], tokens.shape[1]), self.device, MAX_NEW_TOKENS)
        lap("writer_load")
        from src.edm.evidence import aux
        from src.ecw import retrieval
        mined_probabilities = aux.predict(tokens)          # report-mined findings
        vector = [float(r["calibrated_probability"] or 0.0) for f in index.global_slots
                  for r in refined if r["anatomy"] is None and r["finding"] == f.finding]
        vector += [mined_probabilities[l] for l in sorted(mined_probabilities)]
        exemplar = retrieval.nearest(np.array(vector, dtype=np.float32)) if (paths.EXEMPLARS / "bank.npz").is_file() else ""
        dataset = WriterDataset([name], index, features, self.tokenizer, self.writer.arm,
                                mined={name: aux.present(mined_probabilities)}, exemplars={name: exemplar})   # exemplar
        loader = DataLoader(dataset, batch_size=1, collate_fn=lambda items: collate(
            items, self.tokenizer.pad_id, self.tokenizer.prefix_length))
        chosen = json.loads(paths.DECODE_CONFIG.read_text()) if paths.DECODE_CONFIG.is_file() else {}  # decoding choice
        row = decode_rows(self.writer, loader, dataset, self.tokenizer, self.table, MAX_NEW_TOKENS, self.device, bank=self.bank,
                          num_beams=int(chosen.get("num_beams", 1)), length_penalty=float(chosen.get("length_penalty", 1.0)))[0]
        (work / "narrative.txt").write_text(row["narrative"] + "\n")
        # ECC as in the final system (src.ecc.override against FINAL_REFINED, then src.ecc.consensus apply --decisions
        # FINAL_DECISIONS --no-numbers): drop draft sentences that contradict the refined decisions or mention an unknown
        # finding, then the completion redone with the decision records and unknown findings silenced
        from collections import Counter
        from src.ecc import consensus
        from src.ecc.completion import complete_report, decision_row
        from src.ecc.override import filter_draft, global_states
        kept = filter_draft(row["narrative"], global_states(rule_refined_dir, name), "override", Counter())
        decided = decision_row(rule_decisions_dir, name)
        text = complete_report(consensus.consistent(kept, decided), decided, self.table, self.bank)
        silent = frozenset(consensus.unknown_findings(None, name, rule_decisions_dir))
        text = consensus.silence(text, silent)
        lap("decode")

        # consensus edit and reorder, setting chosen on dev (stage 15); no sentence on an unknown finding
        if consensus.CONFIG.is_file() and consensus.SPACE.is_file():
            chosen = json.loads(consensus.CONFIG.read_text())
            query = np.concatenate([consensus.image_row(tokens), np.array(vector, dtype=np.float32)])[None]
            present = {r["finding"] for r in rule_records if r["anatomy"] is None and r["state"] == "present"}
            pseudo = consensus.neighbours_of(query, chosen["k"], chosen["length_weight"], presents=[present],
                                             label_weight=float(chosen.get("label_weight", 0.0)),
                                             drafts=[text], draft_weight=consensus.DRAFT_WEIGHT)[0]
            (work / "written.txt").write_text(text + "\n")
            text = consensus.edit(text, pseudo, consensus.MIN_COUNT, present, bool(chosen.get("reorder", False)),
                                  no_numbers=True, unknown=silent)   # no-numbers rule
            lap("consensus")
        (out / "report.txt").write_text(text + "\n")

        if explain or rag:
            from src.gem import assemble
            bundle = assemble.explain_volume(name, name, text, rule_refined, refined_manifest)
            (out / "explanation.md").write_text(assemble.render_markdown(bundle), encoding="utf-8")
            lap("explain")
            if rag:
                from src.gem import rag as raglib
                llm = raglib.LLM(work / "llm_cache.jsonl", **(llm_options or {}))
                bundle["rag"] = raglib.explain_rag(bundle, llm)
                (out / "explanation.rag.md").write_text(
                    raglib.render_rag_markdown(bundle, bundle["rag"], assemble.knowledge.load()["sources"]), encoding="utf-8")
                lap("rag")
                timing_extra = {"llm_calls": llm.calls, "llm_cache_hits": llm.hits, "llm_model": llm.server_model or llm.model,
                                "llm_reasoning_effort": llm.effort, "llm_max_tokens": llm.max_tokens}
            (out / "explanation.json").write_text(json.dumps(bundle, indent=1) + "\n", encoding="utf-8")
        timing["total"] = round(sum(timing.values()), 3)
        ready = {"report": elapsed.get("consensus", elapsed["decode"])}
        if explain or rag:
            ready["gem_report"] = elapsed["rag" if rag else "explain"]
        record = {"volume": name, "seconds": timing, "elapsed": elapsed, "ready_seconds": ready,
                  "warm_system": warm, "model_load_seconds": self.load_seconds}
        if rag:
            record.update(timing_extra)
        (out / "timing.json").write_text(json.dumps(record, indent=1) + "\n")
        return {"volume": name, "report": text, "seconds": timing, "ready_seconds": ready}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ct", type=Path, nargs="+", required=True, help="NIfTI file(s); one volume per file")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42, choices=paths.SEEDS, help="writer seed")
    parser.add_argument("--raw", action="store_true", help="--ct is a raw CT-RATE NIfTI")
    parser.add_argument("--metadata", type=Path, help="CT-RATE metadata csv (slope, intercept, spacing) for --raw")
    parser.add_argument("--explain", action="store_true", help="also write the GEM explanation")
    parser.add_argument("--rag", action="store_true", help="--explain plus the LLM-written explanation (OpenAI-compatible server, or Claude with CTERG_LLM_BASE_URL=claude-cli)")
    parser.add_argument("--head", type=Path, default=paths.ANATOMY_HEAD)
    parser.add_argument("--inventory", type=Path, default=paths.ANATOMY_INVENTORY)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--thresholds", type=Path, default=paths.DECISION_THRESHOLDS, help="decision-rule thresholds (src.ecc.decision_rule)")
    parser.add_argument("--warmup", type=Path, help="CT run once before the timed CTs and not written out")
    parser.add_argument("--reasoning-effort", help="LLM thinking level, default env CTERG_LLM_REASONING_EFFORT or low; "
                        "values are the server's (Qwen server: none, low, medium, xhigh; Claude: low, medium, high, xhigh, max)")
    parser.add_argument("--llm-max-tokens", type=int, help="reply token limit incl. thinking, default env CTERG_LLM_MAX_TOKENS or 4096")
    args = parser.parse_args()

    pipeline = Pipeline(args.seed, torch.device(args.device), args.head, args.inventory, args.thresholds)
    print(f"models loaded in {pipeline.load_seconds:.1f} s", flush=True)
    if args.warmup:
        with tempfile.TemporaryDirectory() as scratch:
            pipeline.run(args.warmup, Path(scratch), args.raw, args.metadata, args.explain)
        print(f"warm-up done ({args.warmup.name})", flush=True)
    for ct in args.ct:
        target = args.out if len(args.ct) == 1 else args.out / ct.name.removesuffix(".nii.gz")
        target.mkdir(parents=True, exist_ok=True)
        result = pipeline.run(ct, target, args.raw, args.metadata, args.explain, args.rag,
                              {"effort": args.reasoning_effort, "max_tokens": args.llm_max_tokens})
        print(f"{result['volume']}: ready {result['ready_seconds']} s; stages {result['seconds']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
