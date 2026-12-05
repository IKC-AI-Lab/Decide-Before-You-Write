# EDM, evidence decision module

| file | does | stage |
|---|---|---|
| encoder/train_encoder.py, encoder/model.py | 3D encoder trained on the 18 findings | 07 |
| encoder/extract_features.py | frozen encoder features per volume | 08 |
| anatomy/precompute.py, anatomy/train.py, anatomy/predict.py, anatomy/model.py | anatomy head: anatomy masks from the CT | 09 |
| train_region_encoder.py | region-token encoder (encoder + 10 coarse-region tokens) | 10 |
| train_anatomy_readout.py, models.py, data.py | per-anatomy region readout on the frozen region-token encoder | 10 |
| calibration.py | Platt calibration of the global logits on dev | 11 |
| export_evidence.py, inference.py | evidence records E and present / absent / unknown decisions | 11 |
| evidence/refine.py | image-refined evidence (ridge on pooled image features) | 12 |
| evidence/aux.py | report-mined findings: LLM mining of training reports, classifier on encoder features | 12 |
