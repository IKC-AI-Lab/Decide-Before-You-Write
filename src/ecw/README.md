# ECW, evidence-conditioned writer

| file | does | stage |
|---|---|---|
| recase.py | casing table from the training reports | 13 |
| retrieval.py | exemplar: the training report with the nearest evidence | 13, 14 |
| conditioning.py, data.py, tokenizer.py, projector.py, fusion.py | evidence prefix: slots, verbalised evidence, exemplar | 13, 14 |
| model.py, train.py | writer (BioGPT, or the vanilla encoder-decoder for the ablation) and its training; best epoch on the dev loss | 13, 20 |
| recipe.py | same learning-rate grid on dev for every writer cell, then 3 seeds | 13, 20 |
| select_decoding.py | decoding choice on dev | 14 |
| decode.py, narrative.py | drafts (and the draft alone, for the ablation) | 14, 20 |
