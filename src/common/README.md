# common

| folder / file | does |
|---|---|
| paths.py | every input and output location, from configs/experiment.yaml |
| reports.py, clinical_f1.py, runtime.py | report text utilities, finding extractor, process setup |
| data/ | splits, volume cache, scope scan, anatomy inventory, masks, region targets, CTRG adapter (stages 01-06) |
| metrics/ | lexical metrics, RadBERT CE, statistics, GREEN (green/), RaTEScore (text_metrics/) |
| evaluation/ | paired comparisons, safety, calibration, gate curve, evidence swap, GREEN deltas, Holm, summary (stages 17-18) |
| baselines/ | Reg2RG / DiffVP predictions, M3D-LaMed zero-shot, matched template and retrieval arms (stage 16) |
| infer.py | one CT to a report and its GEM explanation |
| figures/ | reasoning chain figure of one CT (Fig. 3) and its PNG rendering |
