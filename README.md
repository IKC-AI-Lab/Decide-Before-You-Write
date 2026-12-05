# CT Evidence-Reasoning Report Generation

Chest CT report generation from the CT volume alone, in four modules:

| module | does | code |
|---|---|---|
| EDM, evidence decision module | 3D encoder + anatomy head (masks from the CT), region readout, calibrated present / absent / unknown decisions for 18 findings, image-refined evidence | [src/edm](src/edm) |
| ECW, evidence-conditioned writer | BioGPT conditioned on the evidence and the nearest training report; writes the draft | [src/ecw](src/ecw) |
| ECC, evidence consistency check | removes draft sentences that contradict the decisions, states missing findings, consensus edit of the writer's draft towards the nearest training reports (found from the image, the evidence and the draft) under evidence locks | [src/ecc](src/ecc) |
| GEM, grounded explanation module | per-sentence support labels, retrieved knowledge and an LLM-written cited explanation; applied after scoring | [src/gem](src/gem) |

![Framework](figures/framework.png)

## Results

Test split, writer seeds 42 / 7 / 123 (mean ± s.d.; baselines run once). BLEU-4, METEOR, ROUGE-L ×100; CE micro F1 against
the reference text, CE label macro F1 against the dataset's abnormality labels; GREEN mean over seeds. All tables, tests
and ablations: [results/](results/README.md) (CSV, written by stage 21).

**RadGenome-ChestCT** (1,564 volumes)

| system | BLEU-4 | METEOR | ROUGE-L | CE micro F1 | CE label macro F1 | GREEN |
|---|---|---|---|---|---|---|
| **Ours** | 28.7 ± 0.3 | 46.8 ± 0.2 | 39.1 ± 0.3 | 0.549 ± 0.001 | 0.516 ± 0.001 | 0.392 |
| Reg2RG | 24.9 | 44.1 | 36.7 | 0.253 | 0.185 | 0.370 |
| DiffVP | 25.1 | 43.5 | 33.3 | 0.403 | 0.327 | 0.341 |
| M3D-LaMed (zero-shot) | 0.7 | 6.2 | 8.8 | 0.194 | 0.149 | 0.015 |
| Reg2RG + ECC | 28.0 | 47.2 | 37.6 | 0.538 | 0.514 | 0.353 |
| DiffVP + ECC | 29.0 | 48.3 | 38.0 | 0.539 | 0.509 | 0.352 |
| M3D-LaMed + ECC | 28.2 | 47.9 | 37.1 | 0.539 | 0.510 | 0.361 |

**CTRG-Chest-548K** (Reg2RG's test split)

| system | BLEU-4 | METEOR | ROUGE-L | CE micro F1 | CE label macro F1 | GREEN |
|---|---|---|---|---|---|---|
| **Ours** | 33.2 ± 0.1 | 51.1 ± 0.3 | 44.9 ± 0.6 | 0.450 ± 0.006 | 0.191 ± 0.015 | 0.440 |
| Reg2RG | 32.0 | 49.7 | 47.8 | 0.361 | 0.056 | 0.470 |
| Reg2RG + ECC | 33.9 | 52.0 | 44.5 | 0.447 | 0.196 | 0.427 |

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
