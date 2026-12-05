"""Report-mined findings: extra evidence beyond the 18 CT-RATE findings, learned from each dataset's own reports.

    python -m src.edm.evidence.aux mine     # LLM: findings (name, side, multiplicity) of every train/dev report (stage
    12)
    python -m src.edm.evidence.aux fit      # vocabulary, cross-fitted image classifier, calibration -> AUX_EVIDENCE (stage 12)

mine   The local LLM of the GEM layer lists the abnormal findings of each TRAINING-split report (dev included, the dev
       labels are used only to report the head's quality) as {finding, side, multiple}. Labels never reach the image
       or evidence inputs: they are training targets only.
fit    Vocabulary = finding names with at least MIN_POSITIVES positive training volumes, plus "<name> (<side>)" and
       "<name> (multiple)" variants that reach the same count. The classifier reads the 3D encoder features of the
       volume
       (stage 08; mean and max over the 864 tokens) through a small MLP; it is cross-fitted on train (K folds, fixed
       recipe), so train volumes get out-of-fold probabilities, as the refined evidence does. Per label: Platt scaling
       and the F1-maximising threshold on the out-of-fold train probabilities; dev and valid use the mean of the fold
       models. Output AUX_EVIDENCE/{train,dev,valid}.json {volume: {label: probability}} and AUX_EVIDENCE/manifest.json
       (labels, thresholds, out-of-fold and dev AUROC/F1).

The writer reads the present labels as words after the 18-finding evidence (`src.ecw.data.verbalise`), only for
labels with out-of-fold train AUROC >= MIN_OOF_AUROC (`reliable`); exemplar retrieval uses every label's probability.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from src.common import paths
from src.common.reports import load_reports, read_volume_list

MIN_POSITIVES = 20
MIN_OOF_AUROC = 0.70     # a label reaches the writer only if its out-of-fold train AUROC shows usable discrimination
FOLDS, EPOCHS, BATCH, LR, WEIGHT_DECAY, HIDDEN, DROPOUT, SEED = 5, 40, 64, 1e-3, 1e-2, 512, 0.3, 20261024
SIDES = ("left", "right", "bilateral")
MINE_SYSTEM = """You read one chest CT report and list its abnormal findings.
Answer with JSON only: {"findings": [{"finding": "<name>", "side": "left|right|bilateral|none", "multiple": true|false}, ...]}.
- <name>: a short radiological noun phrase in the singular, lower case, without side, size, number or location words
  (e.g. "pulmonary nodule", "pleural thickening", "calcified lymph node", "fibrous stripe", "patchy opacity").
- Normal or negated statements are not findings. Return {"findings": []} for a normal report.
- One entry per distinct finding; "multiple" is true when the report describes several of them."""


def canonical(name: str) -> str:
    name = re.sub(r"[^a-z0-9 \-]", " ", str(name).lower())
    name = " ".join(w for w in name.split() if w not in {"small", "multiple", "several", "few", "mild", "slight", "slightly"})
    return re.sub(r"(?<=[a-z]{3}[^ius])s$", "", name).strip()   # plural -> singular (not -is/-us/-ss: bronchiectasis)


def parse(reply: str | None) -> list[dict]:
    try:
        data = json.loads(reply[reply.find("{"):reply.rfind("}") + 1]) if reply else {}
        items = data.get("findings", []) if isinstance(data, dict) else []
    except (ValueError, TypeError, AttributeError):
        return []
    out = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and canonical(item.get("finding", "")):
            side = str(item.get("side", "none")).lower()
            out.append({"finding": canonical(item["finding"]), "side": side if side in SIDES else "none",
                        "multiple": bool(item.get("multiple", False))})
    return out


def mined_path() -> Path:
    return paths.WORK_ROOT / "evidence" / "aux_mined.jsonl"


def mine(args) -> None:
    from src.gem import rag
    volumes = [v.removesuffix(".nii.gz") for split in ("train", "dev")
               for v in read_volume_list(paths.SPLITS / f"{split}_volumes.txt")]
    reports = load_reports(paths.reports_csv("train"), volumes)
    llm = rag.LLM(paths.WORK_ROOT / "evidence" / "aux_llm_cache.jsonl", effort=args.reasoning_effort, max_tokens=args.max_tokens)
    llm.cache_path.parent.mkdir(parents=True, exist_ok=True)

    def one(volume):
        reply = llm.chat([{"role": "system", "content": MINE_SYSTEM}, {"role": "user", "content": reports[volume]}])
        return volume, parse(reply)

    with ThreadPoolExecutor(args.concurrency) as pool:
        rows = list(pool.map(one, [v for v in volumes if v in reports]))
    temporary = mined_path().with_suffix(".jsonl.tmp")
    temporary.write_text("".join(json.dumps({"volume": v, "findings": f}) + "\n" for v, f in rows))
    temporary.replace(mined_path())
    print(json.dumps({"volumes": len(rows), "with_findings": sum(bool(f) for _, f in rows), "model": llm.server_model or llm.model,
                      "parameters": llm.params()}), flush=True)


def label_sets(mined: dict) -> dict:
    """volume -> set of labels: names, '<name> (<side>)' and '<name> (multiple)'."""
    out = {}
    for volume, findings in mined.items():
        labels = set()
        for f in findings:
            labels.add(f["finding"])
            if f["side"] in SIDES:
                labels.add(f"{f['finding']} ({f['side']})")
            if f["multiple"]:
                labels.add(f"{f['finding']} (multiple)")
        out[volume] = labels
    return out


def pooled(split: str, volumes: list[str]) -> np.ndarray:
    rows = []
    for v in volumes:
        seq = torch.load(paths.FEATURES / split / f"{v}.nii.gz.pt", map_location="cpu", weights_only=True)["a_vis_seq"].float()
        rows.append(torch.cat([seq.mean(0), seq.amax(0)]).numpy())
    return np.stack(rows).astype(np.float32)


def train_head(x: np.ndarray, y: np.ndarray, device: torch.device, seed: int):
    torch.manual_seed(seed)
    mean, std = x.mean(0), x.std(0) + 1e-6
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], HIDDEN), torch.nn.GELU(), torch.nn.Dropout(DROPOUT),
                              torch.nn.Linear(HIDDEN, y.shape[1])).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    xt = torch.from_numpy((x - mean) / std).to(device)
    yt = torch.from_numpy(y.astype(np.float32)).to(device)
    pos = yt.mean(0).clamp(1e-3, 1 - 1e-3)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=((1 - pos) / pos).clamp(max=20))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(EPOCHS):
        net.train()
        for idx in torch.randperm(len(xt), generator=generator).split(BATCH):
            opt.zero_grad()
            loss_fn(net(xt[idx.to(device)]), yt[idx.to(device)]).backward()
            opt.step()
    net.eval()
    head = lambda z: net(torch.from_numpy((z - mean) / std).to(device)).detach().float().cpu().numpy()
    head.state = {"model": {k: v.cpu() for k, v in net.state_dict().items()}, "mean": mean, "std": std}
    return head


def platt(logit: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(C=1e4).fit(logit[:, None], y)
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def best_threshold(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    best = (0.5, 0.0)
    for t in np.unique(np.round(p, 3)):
        said = p >= t
        tp = float((said & (y == 1)).sum())
        f1 = 2 * tp / max(float(said.sum() + (y == 1).sum()), 1.0)
        if f1 > best[1]:
            best = (float(t), f1)
    return best


def fit(args) -> None:
    from sklearn.metrics import roc_auc_score
    mined = {json.loads(l)["volume"]: json.loads(l)["findings"] for l in mined_path().read_text().splitlines() if l.strip()}
    labels_of = label_sets(mined)
    train = [v.removesuffix(".nii.gz") for v in read_volume_list(paths.SPLITS / "train_volumes.txt")]
    train = [v for v in train if v in labels_of and (paths.FEATURES / "train" / f"{v}.nii.gz.pt").is_file()]
    counts = collections.Counter(l for v in train for l in labels_of[v])
    vocab = sorted(l for l, n in counts.items() if n >= MIN_POSITIVES)
    if not vocab:
        raise SystemExit("no mined finding reaches MIN_POSITIVES")
    y = np.array([[l in labels_of[v] for l in vocab] for v in train], dtype=np.int64)
    x = pooled("train", train)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folds = np.random.RandomState(SEED).permutation(len(train)) % FOLDS
    oof = np.zeros(y.shape, dtype=np.float32)
    heads = []
    for k in range(FOLDS):
        head = train_head(x[folds != k], y[folds != k], device, SEED + k)
        oof[folds == k] = head(x[folds == k])
        heads.append(head)
    calib, thresholds, quality = {}, {}, {}
    for j, label in enumerate(vocab):
        a, b = platt(oof[:, j], y[:, j])
        p = 1 / (1 + np.exp(-(a * oof[:, j] + b)))
        t, f1 = best_threshold(p, y[:, j])
        calib[label], thresholds[label] = (a, b), t
        quality[label] = {"train_positives": int(y[:, j].sum()), "oof_auroc": float(roc_auc_score(y[:, j], p)), "oof_f1": f1}
    out_dir = paths.AUX_EVIDENCE
    out_dir.mkdir(parents=True, exist_ok=True)

    def export(split: str, volumes: list[str], logits: np.ndarray) -> dict:
        probs = {}
        for i, v in enumerate(volumes):
            probs[v] = {l: float(1 / (1 + np.exp(-(calib[l][0] * logits[i, j] + calib[l][1])))) for j, l in enumerate(vocab)}
        (out_dir / f"{split}.json").write_text(json.dumps(probs) + "\n")
        return probs

    export("train", train, oof)
    for split in ("dev", "valid"):
        volumes = [v.removesuffix(".nii.gz") for v in read_volume_list(paths.SPLITS / f"{split}_volumes.txt")]
        volumes = [v for v in volumes if (paths.FEATURES / split / f"{v}.nii.gz.pt").is_file()]
        z = pooled(split, volumes)
        probs = export(split, volumes, np.mean([h(z) for h in heads], axis=0))
        if split == "dev":
            for l in vocab:
                truth = np.array([l in labels_of.get(v, set()) for v in volumes], dtype=int)
                p = np.array([probs[v][l] for v in volumes])
                if 0 < truth.sum() < len(truth):
                    said = p >= thresholds[l]
                    tp = float((said & (truth == 1)).sum())
                    quality[l]["dev_auroc"] = float(roc_auc_score(truth, p))
                    quality[l]["dev_f1"] = 2 * tp / max(float(said.sum() + truth.sum()), 1.0)
    manifest = {"labels": vocab, "thresholds": thresholds, "platt": calib, "quality": quality, "min_positives": MIN_POSITIVES,
                "recipe": {"folds": FOLDS, "epochs": EPOCHS, "batch": BATCH, "lr": LR, "weight_decay": WEIGHT_DECAY,
                           "hidden": HIDDEN, "dropout": DROPOUT, "seed": SEED}, "train_volumes": len(train)}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    torch.save({"labels": vocab, "folds": [h.state for h in heads], "platt": calib, "thresholds": thresholds},
               out_dir / "heads.pt")       # for single-volume inference
    mean = lambda key: float(np.mean([q[key] for q in quality.values() if key in q]))
    print(f"{len(vocab)} labels; OOF AUROC {mean('oof_auroc'):.3f}, F1 {mean('oof_f1'):.3f}; dev AUROC {mean('dev_auroc'):.3f}, "
          f"F1 {mean('dev_f1'):.3f}", flush=True)


def predict(a_vis_seq: torch.Tensor) -> dict:
    """label -> calibrated probability for one volume's 3D encoder tokens (864, 512), from the saved fold heads; {} when
    the stage has not run (single-volume inference)."""
    path = paths.AUX_EVIDENCE / "heads.pt"
    if not path.is_file():
        return {}
    saved = torch.load(path, map_location="cpu", weights_only=False)
    seq = a_vis_seq.float()
    z = torch.cat([seq.mean(0), seq.amax(0)]).numpy()[None]
    logits = []
    for fold in saved["folds"]:
        hidden, labels = fold["model"]["0.weight"].shape[0], len(saved["labels"])
        net = torch.nn.Sequential(torch.nn.Linear(z.shape[1], hidden), torch.nn.GELU(), torch.nn.Dropout(DROPOUT),
                                  torch.nn.Linear(hidden, labels))
        net.load_state_dict(fold["model"])
        logits.append(net.eval()(torch.from_numpy((z - fold["mean"]) / fold["std"])).detach().numpy()[0])
    mean_logit = np.mean(logits, axis=0)
    return {l: float(1 / (1 + np.exp(-(saved["platt"][l][0] * mean_logit[j] + saved["platt"][l][1]))))
            for j, l in enumerate(saved["labels"])}


def present(probabilities: dict) -> list[str]:
    if not probabilities:
        return []
    manifest = json.loads((paths.AUX_EVIDENCE / "manifest.json").read_text())
    keep = reliable(manifest["quality"])
    return [l for l, p in probabilities.items() if l in keep and p >= manifest["thresholds"][l]]


def reliable(quality: dict) -> set:
    return {l for l, q in quality.items() if q["oof_auroc"] >= MIN_OOF_AUROC}


def load_present(split: str) -> dict:
    """volume -> present reliable aux labels (probability >= the label's threshold), or {} when the stage has not run."""
    manifest_path = paths.AUX_EVIDENCE / "manifest.json"
    if not manifest_path.is_file():
        return {}
    manifest = json.loads(manifest_path.read_text())
    thresholds, keep = manifest["thresholds"], reliable(manifest["quality"])
    probs = json.loads((paths.AUX_EVIDENCE / f"{split}.json").read_text())
    return {v: [l for l, p in row.items() if l in keep and p >= thresholds[l]] for v, row in probs.items()}


def load_probabilities(split: str) -> tuple[list[str], dict]:
    manifest = json.loads((paths.AUX_EVIDENCE / "manifest.json").read_text())
    return manifest["labels"], json.loads((paths.AUX_EVIDENCE / f"{split}.json").read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("mine")
    m.add_argument("--reasoning-effort", default="none")
    m.add_argument("--max-tokens", type=int, default=1024)
    m.add_argument("--concurrency", type=int, default=8)
    sub.add_parser("fit")
    args = parser.parse_args()
    {"mine": mine, "fit": fit}[args.command](args)


if __name__ == "__main__":
    main()
