# ablation (stage 20)

| file | does |
|---|---|
| ablation_eval.py | scores the module ablation (EDM x ECW x ECC, 8 rows) and the consensus edit parts |
| vanilla.py | the base: vanilla 3D ViT encoder (EDM off) + vanilla Transformer decoder (ECW off), and the frozen encoder's tokens |
| vanilla_head.py | linear probe on the frozen vanilla encoder: ECC's decisions when EDM is off |
