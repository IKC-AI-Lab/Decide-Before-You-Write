# CT Evidence-Reasoning Report Generation

Code and results for *Decide Before You Write: A Decision-Constrained Framework for Chest CT Report Generation*.

Chest CT report generation from the CT volume alone, in four modules (with optional abstention applied after draft generation and before ECC filtering):

| module | does | code |
|---|---|---|
| EDM, evidence decision module | 3D encoder + anatomy head (masks from the CT), region readout, calibrated ($Z^{\circ}$) and image-refined ($Z$) decisions for 18 findings forming $K+J$ evidence records ($E$) | [src/edm](src/edm) |
| ECW, evidence-conditioned writer | BioGPT conditioned on the evidence $E$ and the nearest training report; writes the draft $R_0$ before abstention | [src/ecw](src/ecw) |
| ECC, evidence consistency check | optional abstention (post-draft, pre-ECC), removes draft sentences that contradict $Z$ or $Z^{\circ}$ (or mention unknown findings), states missing findings, consensus phrasing from $K_{\mathrm{c}}$ nearest training reports under evidence locks on $Z^{\circ}$ | [src/ecc](src/ecc) |
| GEM, grounded explanation module | per-sentence support labels, retrieved knowledge and a locally run LLM (Qwen3.8-27B) cited explanation; applied after scoring | [src/gem](src/gem) |

![Framework](figures/framework.png)

## Results

Test split, writer seeds 42 / 7 / 123 (mean ± s.d.; baselines run once). BLEU-4, METEOR, ROUGE-L ×100; CE micro F1 against
the reference text, CE label macro F1 against the dataset's abnormality labels; GREEN mean over seeds. All tables, tests
and ablations: [results/](results/README.md) (CSV, written by stage 21).

**RadGenome-ChestCT** (1,564 volumes)

| system | BLEU-4 | METEOR | ROUGE-L | CE micro F1 | CE label macro F1 | GREEN |
|---|---|---|---|---|---|---|
| **Proposed** | 28.69 ± 0.27 | 46.85 ± 0.21 | 39.13 ± 0.31 | 0.550 ± 0.001 | 0.516 ± 0.001 | 0.392 |
| With abstention | 26.91 | 43.61 | 38.39 | 0.543 | 0.497 | 0.438 |
| Reg2RG | 24.89 | 44.10 | 36.66 | 0.253 | 0.185 | 0.370 |
| Reg2RG + ECC | 28.02 | 47.16 | 37.62 | 0.538 | 0.514 | 0.353 |
| M3D-LaMed (zero-shot) | 0.67 | 6.24 | 8.77 | 0.194 | 0.149 | 0.015 |
| M3D-LaMed + ECC | 28.23 | 47.89 | 37.13 | 0.539 | 0.510 | 0.361 |

**CTRG-Chest-548K** (361 volumes, Reg2RG test split)

| system | BLEU-4 | METEOR | ROUGE-L | CE micro F1 | CE label macro F1 | GREEN |
|---|---|---|---|---|---|---|
| **Proposed** | 33.20 ± 0.09 | 51.09 ± 0.31 | 44.95 ± 0.62 | 0.450 ± 0.006 | 0.191 ± 0.015 | 0.440 |
| With abstention | 32.18 | 49.30 | 44.03 | 0.524 | 0.150 | 0.467 |
| Reg2RG | 32.04 | 49.71 | 47.76 | 0.361 | 0.056 | 0.470 |
| Reg2RG + ECC | 32.86 | 51.98 | 44.47 | 0.447 | 0.186 | 0.427 |

"+ ECC": the baseline's report as the draft, passed through the same ECC without re-tuning.

## Install

```bash
bash scripts/setup_env.sh && conda activate ./.conda_env       # project environment (requirements.txt)
GREEN_ENV=resources/green bash src/common/metrics/green/setup.sh # GREEN (stage 18)
bash src/common/metrics/text_metrics/setup.sh                   # RaTEScore (stage 18)
```

## Data

```bash
cp configs/experiment.yaml configs/experiment.local.yaml        # set dataset (radgenome | ctrg) and the data paths
```

RadGenome-ChestCT with the CT-RATE labels; CTRG-Chest-548K (needs the RadGenome run first: its encoder and anatomy head). See [configs/](configs/README.md).

## Run

```bash
bash scripts/run_all.sh            # stages 00-21 for the configured dataset; resumes where it stopped
bash scripts/run_all.sh 15 21      # from the ECC stage on
```

Stages: [scripts/](scripts/README.md). One CT to a report: `python -m src.common.infer --ct <volume.nii.gz> --out <dir> [--rag]`.

## Layout

```
configs/    experiment config, anatomy inventory, evidence record schema
scripts/    stages 00-21 and run_all.sh
src/        EDM/ ECW/ ECC/ GEM/ common/ ablation/
results/    result CSV tables per dataset (stage 21)
example/    seven example CTs and llm_comparison.csv (stage 19)
figures/    framework figure shown above
```

## License

MIT ([LICENSE](LICENSE)). `src/common/metrics/third_party/reg2rg_ce/` is vendored from
[Reg2RG](https://github.com/zhi-xuan-chen/Reg2RG) (Apache-2.0). Datasets, BioGPT, RadBERT, GREEN, RaTEScore, M3D-LaMed and the
fetched resources keep their own licenses and terms.
