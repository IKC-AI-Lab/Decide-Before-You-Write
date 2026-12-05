# third_party/reg2rg_ce - Reg2RG CE classifier code, verbatim

Origin: Reg2RG repository, https://github.com/zhi-xuan-chen/Reg2RG
(license Apache-2.0), directory `evaluation/ce_evaluator_ct2rep/`.
Fetched from `https://raw.githubusercontent.com/zhi-xuan-chen/Reg2RG/main/evaluation/ce_evaluator_ct2rep/`,
main @ 7d94b349, on 2026-10-01. **Changes: none**; the files are byte-identical to upstream.

Do not edit these files. A changed byte changes the instrument behind every CE number
(`src/common/metrics/radbert_ce.py` checks the hashes below before it imports anything).

| file | role in the scorer | sha256 |
|---|---|---|
| `classifier.py` | `RadBertClassifier` (RadBERT-RoBERTa-4m + linear head) | `16df8b3ff2dbddd318dfe367c7da2def2ecf9d842bdf488f5af2d5e1c67442f4` |
| `dataset.py` | `CTDataset` (RoBERTa tokenizer, max_length 512, padding, truncation) | `337488ebd918953a87f01807f23c08f83ef1448a000f38240349bc63ca4f2e5b` |
| `model_trainer.py` | `ModelTrainer.infer()` (sigmoid, threshold 0.5 with `>=`) | `2dc2969cd707b965c10e4f876f3a2e6f15c6b2590eedd06ed9f8a1f4f3d803cd` |
| `augmentation.py` | imported by `dataset.py` (`TextAugment`; unused at inference) | `c32848a946233a8693d9801e40250d9f115f45d219d208170a891a128c999c6a` |
| `cosine_annealing_warmup.py` | imported by `model_trainer.py` (unused at inference) | `7e277bc043563fbc1c02efa764adf08af6d6dcc29f646db4ce9a2cd74aafcc29` |
| `ce_evaluation.py` | **never imported or run**: it pins `CUDA_VISIBLE_DEVICES=6` and runs a whole inference at import. `radbert_ce.py` parses only its `label_cols` list with `ast` | `51beb1dc17981fff0dc269b6209403ab11be0c95f1ca651877e3d1efa0ff8a85` |

Import notes: the files use bare imports (`from classifier import ...`, `from augmentation import ...`),
so `radbert_ce.py` puts this directory on `sys.path` while it imports them and verifies that each
module resolved to a file in this directory.

Pinned inputs (not stored here): HF base `zzxslp/RadBERT-RoBERTa-4m` at revision
`b8b7433023c433567a1b3e6fc3fede831b806e75`; weights `Reg2RG/RadBertClassifier.pth`, sha256
`3ce74736ea6900313c8ecb2e3d287c13186420ccc9c0b14e6978ffa2b38bc249`.
