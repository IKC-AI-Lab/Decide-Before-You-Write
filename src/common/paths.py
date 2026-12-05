"""Every input and output location, in one place, read from the experiment config.

The config (configs/experiment.yaml; CTERG_CONFIG=<file> picks another, configs/experiment.local.yaml wins when it
exists) names the dataset (`radgenome` or `ctrg`) and its paths. Environment variables override it:
    CTERG_DATASET      radgenome | ctrg
    CTERG_DATA_ROOT    RadGenome-ChestCT root: train_preprocessed/, valid_preprocessed/,
                       anatomy_mask/, train_region_mask/, valid_region_mask/, radgenome_files/
    CTERG_LABEL_ROOT   CT-RATE multi_abnormality_labels/ ({train,valid}_predicted_labels.csv)
    CTERG_WORK_ROOT    everything the pipeline derives (default: <repo>/work, <repo>/work_ctrg for CTRG)
    CTERG_RESOURCES    downloaded third-party files (default: <repo>/resources)

For CTRG the adapter (src.common.data.ctrg) writes a RadGenome-shaped view of the dataset to <work_root>/dataset, and
data_root() / label_root() point there, so every later stage reads CTRG the way it reads RadGenome.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS = ("radgenome", "ctrg")


def _config_file() -> Path | None:
    if os.environ.get("CTERG_CONFIG"):
        return Path(os.environ["CTERG_CONFIG"]).expanduser().resolve()
    for name in ("experiment.local.yaml", "experiment.yaml"):
        if (REPO_ROOT / "configs" / name).is_file():
            return REPO_ROOT / "configs" / name
    return None


def _load_config() -> dict:
    path = _config_file()
    config = yaml.safe_load(path.read_text()) if path else {}
    return config or {}


CONFIG_FILE = _config_file()
CONFIG = _load_config()
DATASET = os.environ.get("CTERG_DATASET") or CONFIG.get("dataset") or "radgenome"
if DATASET not in DATASETS:
    raise SystemExit(f"dataset must be one of {DATASETS}, not {DATASET!r} (config {CONFIG_FILE})")
DATASET_CONFIG: dict = (CONFIG.get("datasets") or {}).get(DATASET, {})
RESULT_SUFFIX: str = DATASET_CONFIG.get("result_suffix", "_ctrg" if DATASET == "ctrg" else "")


def _resolve(value) -> Path:
    path = Path(str(value)).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def _env_path(name: str, default: Path | None = None) -> Path:
    value = os.environ.get(name)
    if value:
        return Path(value).expanduser().resolve()
    if default is None:
        raise SystemExit(f"set {name} or its entry in {CONFIG_FILE or 'configs/experiment.yaml'} (see README.md)")
    return default


def _configured(key: str) -> Path | None:
    value = DATASET_CONFIG.get(key)
    if not value or str(value).startswith("/path/to/"):
        return None
    return _resolve(value)


def dataset_setting(key: str, default=None):
    """A value of the selected dataset's config block."""
    return DATASET_CONFIG.get(key, default)


def raw_root() -> Path:
    """CTRG: the dataset as downloaded (volumes and report files)."""
    return _env_path("CTERG_RAW_ROOT", _configured("raw_root"))


def data_root() -> Path:
    """Read on use, so `--help` works before the inputs are configured."""
    if DATASET == "ctrg":
        return WORK_ROOT / "dataset"
    return _env_path("CTERG_DATA_ROOT", _configured("data_root"))


def label_root() -> Path:
    if DATASET == "ctrg":
        return WORK_ROOT / "dataset" / "labels"
    return _env_path("CTERG_LABEL_ROOT", _configured("label_root"))


def reports_dir() -> Path:
    return data_root() / "radgenome_files"


def label_csv(split: str) -> Path:
    """CT-RATE labels; dev volumes come from the train release."""
    return label_root() / ("valid_predicted_labels.csv" if split == "valid" else "train_predicted_labels.csv")


def reports_csv(split: str) -> Path:
    """RadGenome region reports; dev volumes come from the train release."""
    name = "validation_region_report.csv" if split == "valid" else "train_region_report.csv"
    return reports_dir() / name


def result_name(name: str) -> str:
    """A results file name with the dataset suffix: results.json -> results_ctrg.json for CTRG."""
    stem, dot, extension = name.partition(".")
    return f"{stem}{RESULT_SUFFIX}{dot}{extension}"


WORK_ROOT = _env_path("CTERG_WORK_ROOT", _configured("work_root") or REPO_ROOT / ("work_ctrg" if DATASET == "ctrg" else "work"))
RESOURCES = _env_path("CTERG_RESOURCES", _resolve(CONFIG["resources"]) if CONFIG.get("resources") else REPO_ROOT / "resources")

SPLITS = WORK_ROOT / "splits"                       # {train,dev,valid}_volumes.txt, ...
VOLUME_CACHE = WORK_ROOT / "cache" / "volumes_192x192x96"
SCOPE = WORK_ROOT / "scope"                         # evidence_scope/, mask_quality/
ANATOMY_INVENTORY = WORK_ROOT / "edm" / "anatomy_inventory" / "anatomy_reliability_inventory.csv"
FINE_MASKS = WORK_ROOT / "edm" / "region_fine_masks_24x24x12"
COARSE_MASKS = WORK_ROOT / "edm" / "region_coarse_masks_12x12x6"
REGION_TARGETS = WORK_ROOT / "edm" / "region_targets"

ENCODER_CKPT = WORK_ROOT / "encoder" / "best.pt"
FEATURES = WORK_ROOT / "features"                   # {train,dev,valid}/<volume>.nii.gz.pt
ANATOMY = WORK_ROOT / "anatomy"                     # head.pt, features/, masks/ (predicted caches)
ANATOMY_HEAD = ANATOMY / "head.pt"
ANATOMY_FEATURES = ANATOMY / "features"             # {train,dev,valid}_{stage3,stage4,fine,coarse,...}.npy
REGION_ENCODER_CKPT = WORK_ROOT / "edm" / "region_encoder" / "best.pt"
READOUT_CKPT = WORK_ROOT / "edm" / "anatomy_readout" / "best.pt"
CALIBRATOR = WORK_ROOT / "edm" / "evidence_calibrator.json"
DECISIONS = WORK_ROOT / "edm" / "evidence_decisions.json"
EVIDENCE = WORK_ROOT / "edm" / "evidence"          # {train,dev,valid}/<volume>.jsonl + manifest.json
REFINER = WORK_ROOT / "evidence" / "refiner.json"
REFINED = WORK_ROOT / "evidence" / "refined"        # {train,dev,valid}/<volume>.jsonl + manifest.json (reference masks)
# The reported system reads the CT alone: dev/valid evidence from the anatomy head's predicted masks (stage 09).
CT_EVIDENCE = WORK_ROOT / "evidence" / "ct_only" / "records"   # {dev,valid}/<volume>.jsonl + manifest.json
AUX_EVIDENCE = WORK_ROOT / "evidence" / "aux"         # report-mined findings: {train,dev,valid}.json + manifest.json
EXEMPLARS = WORK_ROOT / "writer" / "exemplars"      # exemplar per volume, {train,dev,valid}.json
CT_REFINED = WORK_ROOT / "evidence" / "ct_only" / "refined"    # {dev,valid}/<volume>.jsonl + manifest.json
RULE = WORK_ROOT / "evidence" / "ct_only" / "rule"           # thresholds.json, rule_stats.json (src.ecc.decision_rule)
DECISION_THRESHOLDS = RULE / "thresholds.json"
FINAL_REFINED = RULE / "refined"      # CT_REFINED with the three-way rule: {dev,valid}/<volume>.jsonl (final system)
FINAL_DECISIONS = RULE / "decisions"  # CT_EVIDENCE with the three-way rule: {dev,valid}/<volume>.jsonl (final system)
PRED_FINE_MASKS = ANATOMY / "masks" / "region_fine_masks_24x24x12"
PRED_COARSE_MASKS = ANATOMY / "masks" / "region_coarse_masks_12x12x6"
ABLATION = WORK_ROOT / "ablation"                   # module ablation: evidence/, exemplars/, spaces (stage 20)

RECASE_TABLE = WORK_ROOT / "writer" / "recase_table.json"
PHRASE_BANK = WORK_ROOT / "writer" / "phrase_bank.json"         # phrase bank: ECC phrases (src.ecc.phrases)
DECODE_CONFIG = WORK_ROOT / "writer" / "decode_config.json"     # decoding choice: beam width, length penalty (dev)
WRITER = WORK_ROOT / "writer"                       # seed{S}/model.pt, decodes/<name>/generations.json
RESULTS = WORK_ROOT / "results"
EXPLANATIONS = WORK_ROOT / "explanations"           # <decode>/<volume>.{json,md}, summary.json

REG2RG_FIXTURE = RESOURCES / "reg2rg_label_inferred.csv"
REG2RG_CTRG_FIXTURE = RESOURCES / "reg2rg_ctrg_combined_reports_rm_region_text.csv"
RADBERT_CE_CKPT = RESOURCES / "RadBertClassifier.pth"
DIFFVP_RADGENOME = RESOURCES / "diffvp_radgenome_valid_results.csv"   # DiffVP's released valid predictions

SEEDS = (42, 7, 123)
