# results

Plain CSV tables of the reported numbers, one folder per dataset: `radgenome/` (RadGenome-ChestCT, official validation
split, 1,564 volumes) and `ctrg/` (CTRG-Chest-548K, Reg2RG's released test split; `valid` in the tables means this test
split). Written by `scripts/21_export_results.sh`.

| file | content | stage |
|---|---|---|
| `metrics.csv` | lexical and clinical-efficacy scores of every system, per seed plus `mean` / `sd` | 15–17 |
| `paired_tests.csv` | paired difference of a candidate to a reference system, per seed, with patient-bootstrap 95% intervals | 17 |
| `safety.csv` | false stated / false denied findings per report and finding-level precision, recall, F1 | 17 |
| `gate_selection_dev.csv`, `gate_curve.csv` | confidence-gate candidates on dev (`chosen = 1`) and the gate's precision / recall curve | 15, 17 |
| `green.csv`, `green_tests.csv`, `green_error_types.csv` | GREEN score per system and seed, paired GREEN tests, GREEN error counts per report | 18 |
| `ratescore.csv`, `ratescore_tests.csv` | RaTEScore per system and paired RaTEScore differences per seed | 18 |
| `holm_tests.csv` | the pre-specified contrasts with Holm-corrected p-values (`in_family = 1`) | 18 |
| `gem_flags.csv` | GEM risk flags: threshold chosen on dev, sensitivity / specificity / PPV on dev and test | 19 |
| `ablation_modules.csv` | module ablation (EDM × ECW × ECC), dev and test, per seed plus `mean` / `sd` | 20 |
| `ablation_consensus.csv` | parts of the consensus edit (written, neighbours only, no locks, no length, no reorder, full) | 20 |
| `evidence_decisions.csv` | EDM decisions against the labels: macro F1, macro AUROC, present findings per volume | 20 |
| `swap_test.csv` | dev evidence-swap test: reports from the matched vs another patient's evidence | 17 |
| `edm_training.csv` | best dev macro AUROC of the encoder, region-token encoder and anatomy readout | 07–10 |
| `anatomy_head.csv` | Dice and MAE of the predicted anatomy masks, coarse regions and the 195 fine anatomies | 09 |
| `calibration.csv` | per-finding calibration parameters | 11 |

## Systems

| system | what it is |
|---|---|
| `final` | the reported system: draft (ECW) checked and edited by ECC |
| `preedit` | the final system before the consensus edit (override filter and completion only) |
| `gated` | the final system with the confidence gate chosen on dev |
| `norefine` | the final system without image-refined evidence |
| `reg2rg`, `diffvp` | released predictions of Reg2RG and DiffVP (DiffVP: RadGenome only), rescored with our scorer |
| `m3d` | M3D-LaMed-Phi-3-4B zero-shot (RadGenome only) |
| `<baseline>_ecc` | that baseline's report as the draft, passed through the same ECC (no setting re-tuned) |
| `reg2rg_completed` | Reg2RG after ECC's completion step only, before the consensus edit |
| `template_edit`, `retrieval_ecc` | matched arms without the writer: ECC completion of the decisions, or the nearest training report filtered and completed, each with the same edit |

A baseline run once has one row with an empty `seed`.

## Columns

- `bleu1`–`bleu4`, `meteor`, `rouge_l`, `cider`: ×100, against the region-combined reference report.
- `ce_ref_*`: the RadBERT CE classifier's 18 labels on the generated report against its labels on the reference text;
  `ce_lab_*`: against the dataset's own abnormality labels (CT-RATE for RadGenome); `project_macro_f1`: the project's
  sentence-level finding F1.
- `*_ci_low`, `*_ci_high`: patient-clustered bootstrap 95% interval. `sd`: sample standard deviation over seeds 42, 7, 123.
- Ablation flags are 1 = module on; `edm1_ecw1_ecc1` is the full system.
