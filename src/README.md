# src

| folder | module |
|---|---|
| [edm/](edm/README.md) | evidence decision module |
| [ecw/](ecw/README.md) | evidence-conditioned writer |
| [ecc/](ecc/README.md) | evidence consistency check |
| [gem/](gem/README.md) | grounded explanation module |
| [common/](common/README.md) | paths, data preparation, metrics, evaluation, baselines, one-CT inference |
| [ablation/](ablation/README.md) | module ablation scoring and its extra arms |

Every module runs as `python -m src.<folder>.<module>`; the stages in `scripts/` call them.
