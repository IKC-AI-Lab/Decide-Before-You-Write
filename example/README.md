# example

Seven test CTs through the one-CT pipeline (`python -m src.common.infer --rag`), with the CT as the only input, timed as a
running system. Written by `scripts/19_explain.sh`.

| # | volume | main report | GEM report | main report ready | GEM report ready |
|---|---|---|---|---|---|
| 1 | valid_1002_a_1 | [report.txt](valid_1002_a_1/report.txt) | [explanation.md](valid_1002_a_1/explanation.md) | 63.6 s | 191.1 s |
| 2 | valid_1122_a_1 | [report.txt](valid_1122_a_1/report.txt) | [explanation.md](valid_1122_a_1/explanation.md) | 69.1 s | 126.2 s |
| 3 | valid_114_a_1 | [report.txt](valid_114_a_1/report.txt) | [explanation.md](valid_114_a_1/explanation.md) | 138.8 s | 234.3 s |
| 4 | valid_1161_a_1 | [report.txt](valid_1161_a_1/report.txt) | [explanation.md](valid_1161_a_1/explanation.md) | 49.4 s | 151.1 s |
| 5 | valid_202_a_1 | [report.txt](valid_202_a_1/report.txt) | [explanation.md](valid_202_a_1/explanation.md) | 140.6 s | 190.9 s |
| 6 | valid_391_a_1 | [report.txt](valid_391_a_1/report.txt) | [explanation.md](valid_391_a_1/explanation.md) | 71.1 s | 173.0 s |
| 7 | valid_843_a_1 | [report.txt](valid_843_a_1/report.txt) | [explanation.md](valid_843_a_1/explanation.md) | 119.0 s | 163.7 s |

Files per volume: `report.txt` (final report, after ECC), `explanation.md` (GEM report written by the LLM),
`explanation.json` (GEM bundle: claims, support labels, cited evidence and knowledge), `evidence.jsonl` (EDM evidence
records), `timing.json` (seconds per step and when each report is ready).

- Times are seconds after the CT is given to the running system, from the timed run in
  [runtime_examples.csv](../results/radgenome/runtime_examples.csv) (median report 71.1 s, GEM report 173.0 s); the
  per-volume `timing.json` files come from a separate run of the same CTs and show longer times. The GEM report uses the
  local Qwen3.8-27B at thinking level `low`.
- [llm_comparison.csv](llm_comparison.csv): the same seven CTs with Qwen3.8-27B at each thinking level (`none`, `low`,
  `medium`, `xhigh`) and with Claude Opus 5.5, one row per run: speed, rule checks of the LLM text and blind 1–5 ratings
  by three LLM judges. The main reports are identical in every run.
- The volumes are chosen by GEM support labels only, never the ground truth; they are well-supported reports, not
  typical ones. GEM labels describe agreement with the model's own evidence, not clinical correctness.
