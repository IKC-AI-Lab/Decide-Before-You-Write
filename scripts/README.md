# Stages

Run in order with `bash scripts/run_all.sh [FIRST] [LAST]`; each stage skips what it already finished. Outputs go to the
work root of the configured dataset; stage 21 writes the reported numbers as CSV tables into `results/<dataset>/`.

| stage | module | does |
|---|---|---|
| 00_fetch_resources | data | third-party files: Reg2RG / DiffVP predictions, CE classifier, BioGPT, RadBERT, M3D-LaMed (sha256-checked) |
| 01_build_splits | data | train / dev / valid splits (CTRG: the RadGenome-shaped view first) |
| 02_cache_volumes | data | 192x192x96 volume cache |
| 03_scan_scope | data | mask-quality scan (RadGenome) |
| 04_anatomy_inventory | data | anatomy reliability inventory (RadGenome) |
| 05_build_masks | data | fine and coarse anatomy mask caches (CTRG: predicted) |
| 06_region_targets | data | region-by-finding targets |
| 07_train_encoder | EDM | 3D encoder |
| 08_extract_features | EDM | frozen encoder features |
| 09_train_anatomy_head | EDM | anatomy head; predicted masks of dev / valid |
| 10_train_edm | EDM | region-token encoder, anatomy readout |
| 11_export_evidence | EDM | calibration, evidence and decisions (reference and predicted masks) |
| 12_refine_evidence | EDM | image-refined evidence, report-mined findings |
| 13_train_writer | ECW | casing table, phrase bank, exemplars, BioGPT writer (3 seeds) |
| 14_decode_drafts | ECW | decoding choice on dev, drafts, evidence-swap decodes |
| 15_ecc | ECC | final system: override filter + evidence consistency + completion + consensus edit of the draft; optional gate chosen on dev |
| 16_baselines | evaluation | Reg2RG, DiffVP, M3D-LaMed alone and with ECC; matched template and retrieval arms |
| 17_evaluate | evaluation | paired lexical + CE, safety, calibration, gate curve, evidence-swap test |
| 18_llm_metrics | evaluation | GREEN, RaTEScore, Holm-corrected contrasts, summary |
| 19_explain | GEM | GEM on the final system, risk flags, examples, LLM comparison |
| 20_ablation | ablation | vanilla encoder-decoder base, EDM / ECW swapped in, ECC added (8 rows, GREEN on test); consensus edit parts; without refinement |
| 21_export_results | results | reported numbers as the CSV tables in results/ |

GPU settings: `CUDA_VISIBLE_DEVICES`, `NPROC` (torchrun stages), `GPUS` (stage 09), `M3D_PYTHON` / `M3D_GPU` (stage 16),
`GREEN_ENV`, `TEXT_METRICS_ENV`, `METRIC_GPU` (stage 18). LLM: `CTERG_LLM_BASE_URL`, `CTERG_LLM_API_KEY` (stages 01 CTRG, 12, 19).
