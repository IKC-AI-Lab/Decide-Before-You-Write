"""Reg2RG's clinical-efficacy (CE) classifier as a scorer: RadBERT multi-label labels on report text.

Reg2RG (arXiv:2411.15539) measures CE by running the CT-CLIP RadBERT classifier
(`RadBertClassifier.pth`, 18 CT-RATE abnormality labels) over a report. The classifier code is Reg2RG's
own, vendored verbatim in `third_party/reg2rg_ce/` (see its PROVENANCE.md; hashes are re-checked before
anything is imported). This is a different instrument from the regex extractor in `src.common.clinical_f1`;
the two must not be mixed.

Reported numbers use CPU fp32: `load_model("cpu")` is the default. Pinned inputs, a mismatch is a hard error:
  * HF base `zzxslp/RadBERT-RoBERTa-4m` at HF_REVISION. The vendored classes call `from_pretrained` with the
    repo id and no revision, so during construction the id is redirected to the local snapshot of that revision.
  * checkpoint `RadBertClassifier.pth` (paths.RADBERT_CE_CKPT) with sha256 CHECKPOINT_SHA256, loaded with
    `strict=False` and then checked to be strict except for the constant `position_ids` buffer that older
    transformers saved and 4.57 no longer declares.

`predict()` classifies each unique text once, in first-seen order, batch size 8 (batch composition changes
float noise, so both are part of the protocol), through Reg2RG's `CTDataset` (max_length 512) and
`ModelTrainer.infer()` (sigmoid >= 0.5). `official_labels()` reads the CT-RATE labels and `f1_scores()` is
sklearn `classification_report(y_true=official, y_pred=CE labels, zero_division=0)`.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.common import paths

VENDOR_DIR = Path(__file__).resolve().parent / "third_party" / "reg2rg_ce"

HF_REPO = "zzxslp/RadBERT-RoBERTa-4m"
HF_REVISION = "b8b7433023c433567a1b3e6fc3fede831b806e75"
CHECKPOINT_SHA256 = "3ce74736ea6900313c8ecb2e3d287c13186420ccc9c0b14e6978ffa2b38bc249"
MAX_LENGTH = 512
THRESHOLD = 0.5
DEFAULT_BATCH_SIZE = 8
BENIGN_UNEXPECTED_KEYS = ["model.embeddings.position_ids"]

VENDORED_SHA256 = {
    "augmentation.py": "c32848a946233a8693d9801e40250d9f115f45d219d208170a891a128c999c6a",
    "ce_evaluation.py": "51beb1dc17981fff0dc269b6209403ab11be0c95f1ca651877e3d1efa0ff8a85",
    "classifier.py": "16df8b3ff2dbddd318dfe367c7da2def2ecf9d842bdf488f5af2d5e1c67442f4",
    "cosine_annealing_warmup.py": "7e277bc043563fbc1c02efa764adf08af6d6dcc29f646db4ce9a2cd74aafcc29",
    "dataset.py": "337488ebd918953a87f01807f23c08f83ef1448a000f38240349bc63ca4f2e5b",
    "model_trainer.py": "2dc2969cd707b965c10e4f876f3a2e6f15c6b2590eedd06ed9f8a1f4f3d803cd",
}

SPLITS = ("dev", "valid")
_VOLUME_PREFIX = {"dev": "train_", "valid": "valid_"}

# Set by load_model(): local directory of the pinned HF snapshot, so predict() tokenises with the same revision.
_STATE: Dict[str, object] = {"snapshot_dir": None}


def sha256_file(path, block: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(block), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_label_cols() -> List[str]:
    """The 18 labels in the order Reg2RG's ce_evaluation.py defines (parsed, not retyped; the file itself
    pins a GPU and runs inference at import, so it is never imported)."""
    tree = ast.parse((VENDOR_DIR / "ce_evaluation.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "label_cols" for t in node.targets):
            return list(ast.literal_eval(node.value))
    raise RuntimeError("label_cols not found in ce_evaluation.py")


LABELS: List[str] = _parse_label_cols()


def verify_vendored_code() -> Dict[str, str]:
    found = {name: sha256_file(VENDOR_DIR / name) for name in VENDORED_SHA256}
    bad = {n: h for n, h in found.items() if h != VENDORED_SHA256[n]}
    if bad:
        raise RuntimeError(f"vendored Reg2RG code differs from the pinned hashes: {bad}")
    return found


def _import_reg2rg():
    """Import Reg2RG's modules (bare imports, hence the sys.path entry) and check where they came from."""
    verify_vendored_code()
    sys.path.insert(0, str(VENDOR_DIR))
    try:
        import classifier
        import dataset
        import model_trainer
    finally:
        sys.path.remove(str(VENDOR_DIR))
    for module in (classifier, dataset, model_trainer):
        origin = Path(module.__file__).resolve().parent
        if origin != VENDOR_DIR.resolve():
            raise RuntimeError(f"module '{module.__name__}' resolved to {module.__file__}, not to {VENDOR_DIR}; "
                               "another module of the same name shadows Reg2RG's")
    return classifier.RadBertClassifier, dataset.CTDataset, model_trainer.ModelTrainer


def _snapshot_dir(allow_download: bool) -> Path:
    from huggingface_hub import snapshot_download
    kwargs = {"repo_id": HF_REPO, "revision": HF_REVISION}
    try:
        path = Path(snapshot_download(local_files_only=True, **kwargs))
    except Exception as local_error:  # LocalEntryNotFoundError and friends
        if not allow_download:
            raise RuntimeError(f"HF snapshot {HF_REPO}@{HF_REVISION} is not in the cache and downloads are "
                               f"disabled: {local_error}") from local_error
        path = Path(snapshot_download(**kwargs))
    if path.name != HF_REVISION:
        raise RuntimeError(f"HF snapshot directory {path} is not revision {HF_REVISION}")
    return path


@contextlib.contextmanager
def _redirect_repo_id(snapshot_dir: Path):
    """While active, `from_pretrained('zzxslp/RadBERT-RoBERTa-4m')` loads the pinned local snapshot."""
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    originals = []
    for cls in (AutoConfig, AutoModel, AutoTokenizer):
        original = cls.__dict__.get("from_pretrained")  # None when inherited from a base class
        underlying = cls.from_pretrained

        def patched(klass, name, *args, _underlying=underlying, **kwargs):
            return _underlying(str(snapshot_dir) if name == HF_REPO else name, *args, **kwargs)

        setattr(cls, "from_pretrained", classmethod(patched))
        originals.append((cls, original))
    try:
        yield
    finally:
        for cls, original in originals:
            if original is None:
                delattr(cls, "from_pretrained")
            else:
                setattr(cls, "from_pretrained", original)


def load_model(device: str = "cpu", checkpoint=None, allow_download: bool = True):
    """Reg2RG's `RadBertClassifier` (fp32, eval mode) with Reg2RG's checkpoint, both pinned."""
    import torch
    RadBertClassifier, _, _ = _import_reg2rg()
    checkpoint = Path(checkpoint) if checkpoint else paths.RADBERT_CE_CKPT
    if not checkpoint.is_file():
        raise FileNotFoundError(f"RadBERT CE checkpoint not found: {checkpoint}; run scripts/00_fetch_resources.sh")
    actual = sha256_file(checkpoint)
    if actual != CHECKPOINT_SHA256:
        raise RuntimeError(f"{checkpoint} has sha256 {actual}, pinned to {CHECKPOINT_SHA256}")
    snapshot = _snapshot_dir(allow_download)
    with _redirect_repo_id(snapshot):
        model = RadBertClassifier(n_classes=len(LABELS))
    state = torch.load(checkpoint, map_location="cpu")
    # strict=True fails on exactly one key (`model.embeddings.position_ids`, a constant arange that older
    # transformers saved as a persistent buffer). Everything else must match.
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys:
        raise RuntimeError(f"checkpoint lacks keys: {result.missing_keys}")
    if list(result.unexpected_keys) != BENIGN_UNEXPECTED_KEYS:
        raise RuntimeError(f"unexpected checkpoint keys: {result.unexpected_keys}")
    stored = state["model.embeddings.position_ids"].reshape(-1)
    own = model.model.embeddings.position_ids.reshape(-1)
    if not torch.equal(stored, own[:stored.numel()]):
        raise RuntimeError("checkpoint position_ids differ from the model's own constant buffer")
    model = model.float().to(torch.device(device)).eval()
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise RuntimeError("model is not fp32")
    _STATE["snapshot_dir"] = snapshot
    return model


def predict(texts: Sequence[str], model, batch_size: int = DEFAULT_BATCH_SIZE,
            threads: int | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """(labels uint8 [n,18], logits float32 [n,18]) in the order of `texts`, label order `LABELS`."""
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader, SequentialSampler

    texts = list(texts)
    bad = [i for i, t in enumerate(texts) if not isinstance(t, str)]
    if bad:
        raise TypeError(f"texts must be str; rows {bad[:5]} are not")
    if _STATE["snapshot_dir"] is None:
        raise RuntimeError("call load_model() before predict()")
    if not texts:
        return np.zeros((0, len(LABELS)), np.uint8), np.zeros((0, len(LABELS)), np.float32)
    _, CTDataset, ModelTrainer = _import_reg2rg()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    previous_threads = torch.get_num_threads()
    if threads:
        torch.set_num_threads(int(threads))
    unique = list(dict.fromkeys(texts))
    index_of = {t: i for i, t in enumerate(unique)}
    captured: List[np.ndarray] = []
    handle = model.register_forward_hook(lambda module, inputs, output: captured.append(output.detach().cpu().numpy()))
    try:
        with _redirect_repo_id(_STATE["snapshot_dir"]):
            dataset = CTDataset(pd.DataFrame({"report": unique}), len(LABELS), LABELS, "report", MAX_LENGTH, infer=True)
        loader = DataLoader(dataset, sampler=SequentialSampler(dataset), batch_size=batch_size, num_workers=0)
        device = next(model.parameters()).device
        # save_path is never used by infer(); the training arguments are None/0.
        trainer = ModelTrainer(model, {"test": loader}, len(LABELS), 0, None, None, device, "", LABELS, threshold=THRESHOLD)
        unique_labels = trainer.infer()
    finally:
        handle.remove()
        torch.set_num_threads(previous_threads)
    unique_logits = np.concatenate(captured, axis=0)
    if unique_labels.shape != (len(unique), len(LABELS)) or unique_logits.shape != unique_labels.shape:
        raise RuntimeError(f"unexpected output shapes {unique_labels.shape} / {unique_logits.shape} for {len(unique)} texts")
    rows = np.asarray([index_of[t] for t in texts])
    return unique_labels[rows].astype(np.uint8), unique_logits[rows].astype(np.float32)


def normalise_volume(volume: str) -> str:
    """Volume id without the `.nii.gz` suffix and surrounding whitespace."""
    volume = str(volume).strip()
    return volume[:-len(".nii.gz")] if volume.endswith(".nii.gz") else volume


def official_labels(volumes: Sequence[str], split: str) -> np.ndarray:
    """Official CT-RATE labels [n,18] int, rows in the order of `volumes`, columns in `LABELS` order.

    split 'dev' reads the train label file (ids `train_*`), 'valid' the valid one (ids `valid_*`).
    A volume of the other split, an unknown volume or a non-0/1 value is an error.
    """
    import pandas as pd
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    path = paths.label_csv(split)
    if not path.is_file():
        raise FileNotFoundError(f"official label file not found: {path}")
    ids = [normalise_volume(v) for v in volumes]
    wrong = [v for v in ids if not v.startswith(_VOLUME_PREFIX[split])]
    if wrong:
        raise ValueError(f"split '{split}' expects '{_VOLUME_PREFIX[split]}*' volumes; got {wrong[:3]}")
    frame = pd.read_csv(path)
    if frame["VolumeName"].duplicated().any():
        raise ValueError(f"duplicate VolumeName in {path}")
    frame = frame.set_index("VolumeName")
    wanted = [f"{v}.nii.gz" for v in ids]
    missing = [v for v in wanted if v not in frame.index]
    if missing:
        raise KeyError(f"{len(missing)} volumes missing from {path.name}, e.g. {missing[:3]}")
    absent = [c for c in LABELS if c not in frame.columns]
    if absent:
        raise KeyError(f"{path.name} lacks label columns {absent}")
    y = frame.loc[wanted, LABELS].to_numpy()
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError(f"{path.name}: labels are not 0/1")
    return y.astype(int)


def f1_scores(y_true, y_pred) -> dict:
    """Macro/micro F1 (+ precision/recall) and per-label scores: sklearn
    `classification_report(y_true, y_pred, target_names=LABELS, zero_division=0)`."""
    from sklearn.metrics import classification_report
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    if y_true.shape != y_pred.shape or y_true.ndim != 2 or y_true.shape[1] != len(LABELS):
        raise ValueError(f"expected two [n,{len(LABELS)}] arrays, got {y_true.shape} and {y_pred.shape}")
    report = classification_report(y_true, y_pred, target_names=LABELS, output_dict=True, zero_division=0)
    pick = lambda key: {"precision": report[key]["precision"], "recall": report[key]["recall"],
                        "f1": report[key]["f1-score"], "support": int(report[key]["support"])}
    return {
        "macro_f1": report["macro avg"]["f1-score"], "micro_f1": report["micro avg"]["f1-score"],
        "macro_precision": report["macro avg"]["precision"], "macro_recall": report["macro avg"]["recall"],
        "micro_precision": report["micro avg"]["precision"], "micro_recall": report["micro avg"]["recall"],
        "positives_per_volume": float(y_pred.sum(1).mean()),
        "per_label": {label: pick(label) for label in LABELS},
    }
