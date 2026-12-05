"""CTRG-Chest-548K adapter: a RadGenome-shaped view of the dataset, so every later stage reads it unchanged.

    python -m src.common.data.ctrg prepare    # split, ids, report CSVs, sentence presence rows, labels -> <WORK_ROOT>/dataset
    python -m src.common.data.ctrg masks      # anatomy-mask targets from the RadGenome-trained EDM anatomy head -> FINE/COARSE_MASKS
    python -m src.common.data.ctrg segment    # training and dev reports split into regions by the LLM (stage 01
    build_splits)

The whole framework is trained on CTRG, as the papers that report RadGenome-ChestCT and CTRG train on CTRG: the 3D
encoder
encoder starts from the RadGenome-trained weights (stage 07 `--init`), and every later stage is trained on CTRG's own
training split. CTRG (1,804 chest CT volumes, one English report each) has no CT-RATE labels,
no anatomy masks and no region reports; every choice is in the config (configs/experiment.yaml, `ctrg` block):
- split: the test set is Reg2RG's released CTRG test split (`test_list`, configs/ctrg_test_volumes.txt: the 361
  volumes of resources/reg2rg_ctrg_combined_reports_rm_region_text.csv), so ours and Reg2RG's reports are scored on the same volumes
  against the same reference text, as on RadGenome; without `test_list`, a random `test_ratio` share. `dev_ratio` of the rest is
  carved by stage 01 as the development split. Volume i becomes `train_<i>_a_1` or `valid_<i>_a_1` (one volume per
  patient), mapping in dataset/id_map.csv.
- reports: the training and dev reports split into regions by an LLM (`segment`), as Reg2RG did, are the
  generation targets; the test reference is Reg2RG's released region-combined text.
- labels: the 18 CT-RATE findings read from the report by Reg2RG's RadBERT classifier (the CE instrument), the way
  CT-RATE's own labels were read from its reports by a text classifier.
- region supervision: presence rows (anatomy, phrase, yes/no) from the report's clauses, anatomy words mapped onto
  the inventory, in the format of RadGenome's presence-VQA tables, for src.common.data.region_targets.
- anatomy masks: predicted from the CT by the RadGenome-trained EDM anatomy head, so all CTRG evidence is CT-only.
- labels and region supervision train the EDM on CTRG, as CT-RATE labels and RadGenome presence rows do on
  RadGenome; they also serve the evaluation.
- intensity: the volumes are 8-bit slices exported in one lung window; values are mapped back to approximate HU with
  that window before the usual [-1000, 1000] HU scaling.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np

from src.common import paths
from src.common import clinical_f1 as metric

LETTER = "a"


def volume_id(index: int, test: bool) -> str:
    return f"{'valid' if test else 'train'}_{index}_{LETTER}_1"


def window() -> tuple[float, float]:
    w = paths.dataset_setting("window", {}) or {}
    return float(w.get("level", -500)), float(w.get("width", 1500))


def load_hu(source: Path) -> np.ndarray:
    """A CTRG volume as approximate HU in the orientation of the RadGenome cache (x, y, z).

    The file stores (z, y, x) with the first slice at the top of the chest, the first row anterior and the first
    column on the patient's right (radiological display); the RadGenome arrays run the other way on all three axes.
    """
    level, width = window()
    raw = np.asanyarray(nib.load(str(source)).dataobj).astype(np.float32)
    hu = level - width / 2 + raw / 255.0 * width
    hu = np.ascontiguousarray(hu.transpose(2, 1, 0)[::-1, ::-1, ::-1])
    return crop_to_body(hu) if paths.dataset_setting("crop_to_body", False) else hu


def crop_to_body(hu: np.ndarray, threshold: float = -500.0, min_pixels: int = 1500, margin: int = 4) -> np.ndarray:
    """Remove the burned-in scanner text and crop in-plane to the patient, the framing of the RadGenome volumes.

    CTRG keeps the whole reconstruction field with scanner text in the corners. On every axial slice, bright connected
    components (above `threshold` HU) smaller than `min_pixels` (the text glyphs; the body and the table are far larger)
    are set to the background value; the volume is then cropped in-plane to what remains (z is kept whole)."""
    from scipy import ndimage
    background = float(hu.min())
    out = hu.copy()
    keep = np.zeros(hu.shape[:2], bool)
    for z in range(hu.shape[2]):
        bright = hu[:, :, z] > threshold
        labels, count = ndimage.label(bright)
        if count == 0:
            continue
        sizes = np.bincount(labels.ravel())
        small = np.isin(labels, np.nonzero(sizes < min_pixels)[0]) & bright
        out[:, :, z][small] = background
        keep |= bright & ~small
    if not keep.any():
        return out
    xs, ys = np.where(keep)
    x0, x1 = max(0, xs.min() - margin), min(hu.shape[0], xs.max() + 1 + margin)
    y0, y1 = max(0, ys.min() - margin), min(hu.shape[1], ys.max() + 1 + margin)
    return np.ascontiguousarray(out[x0:x1, y0:y1, :])


# ---- report clauses -> presence rows -------------------------------------------------------------------------
_SIDE = re.compile(r"\b(right|left|both|bilateral|double)\b")
_LOBE = re.compile(r"\b(upper|middle|lower)\b")
ANATOMY_WORDS: list[tuple[re.Pattern, list[str]]] = [
    (re.compile(r"mediastin"), ["mediastinal tissue"]),
    (re.compile(r"\bheart|cardiac|pericard|coronary"), ["heart"]),
    (re.compile(r"\baort"), ["aorta"]),
    (re.compile(r"esophag|oesophag"), ["esophagus"]),
    (re.compile(r"trachea"), ["trachea"]),
    (re.compile(r"bronch"), ["bronchie"]),
    (re.compile(r"thyroid"), ["thyroid"]),
    (re.compile(r"\bliver|hepat"), ["liver", "abdominal tissue"]),
    (re.compile(r"kidney|renal"), ["kidney", "abdominal tissue"]),
    (re.compile(r"adrenal"), ["adrenal gland", "abdominal tissue"]),
    (re.compile(r"gallbladder"), ["gallbladder", "abdominal tissue"]),
    (re.compile(r"spleen|splenic"), ["spleen", "abdominal tissue"]),
    (re.compile(r"abdom"), ["abdominal tissue"]),
    (re.compile(r"supraclavicular|clavic"), ["clavicle"]),
    (re.compile(r"\bribs?\b"), ["rib", "bone"]),
    (re.compile(r"vertebra|spine|spinal"), ["vertebrae", "bone"]),
    (re.compile(r"stern"), ["sternum", "bone"]),
    (re.compile(r"humer"), ["humerus", "bone"]),
    (re.compile(r"scapul"), ["scapula", "bone"]),
    (re.compile(r"\bbone|osseous|skelet"), ["bone"]),
    (re.compile(r"breast"), ["breast"]),
]


def anatomy_nodes(clause: str) -> list[str]:
    """Inventory anatomies a clause names (lung lobes with side when it says so)."""
    text = clause.lower()
    nodes: list[str] = []
    if re.search(r"\blung|pulmonar|\blobe|hil(um|i|ar)\b|parenchym", text):
        nodes.append("lung")
        sides = set(_SIDE.findall(text))
        both = bool(sides & {"both", "bilateral", "double"}) or {"right", "left"} <= sides
        side = [] if both else [s for s in ("right", "left") if s in sides]
        for s in side:
            nodes.append(f"{s} lung")
        for lobe in set(_LOBE.findall(text)):
            if lobe == "middle":
                nodes.append("right lung middle lobe")
                continue
            nodes.append(f"lung {lobe} lobe")
            nodes += [f"{s} lung {lobe} lobe" for s in side]
    for pattern, names in ANATOMY_WORDS:
        if pattern.search(text):
            nodes += [n for n in names if n not in nodes]
    return nodes


def presence_rows(volume: str, report: str) -> list[tuple[str, str, str, str]]:
    """(Volumename, Anatomy path, Finding phrase, Presence) per clause that names an anatomy, like RadGenome's
    presence-VQA rows; a clause without an anatomy inherits its sentence's."""
    rows = []
    for sentence in metric._SENT_SPLIT.split(report or ""):
        sentence_nodes = anatomy_nodes(sentence)
        for clause in metric._CLAUSE_SPLIT.split(sentence):
            clause = clause.strip()
            if not clause:
                continue
            nodes = anatomy_nodes(clause) or sentence_nodes
            if not nodes:
                continue
            lower = clause.lower()
            negated = bool(metric._NEG_POST.search(lower) or metric._NEG_PRE.search(lower) or metric._NORMAL.search(lower))
            rows.append((f"{volume}.nii.gz", "/".join(nodes), re.sub(r"[;]", " ", clause), "No." if negated else "Yes."))
    return rows


# ---- region segmentation of the training reports (Reg2RG's procedure) ------------------------------------------
# Reg2RG's CTRG reference is the report split into regions by an LLM (Qwen2.5-14B) and recombined in region order;
# it released only the test references. The training and dev reports are segmented the same way here, with the
# local LLM of the GEM layer, so the writer learns the order it is scored against (as on RadGenome).
SEGMENT_SYSTEM = """You split a chest CT report into anatomical regions.
Regions: abdomen, bone, breast, esophagus, heart, lung, mediastinum, pleura, thyroid, trachea and bronchie.
Every part of the report goes to exactly one region. Keep the report's own words: copy a sentence that describes one
region verbatim. When a sentence describes several regions, split it at its commas into clauses and give each region
its own clause or clauses as a separate sentence: capitalise the first word, drop a leading "and", end with a period,
and change nothing else. Never give the same words to two regions. A part about the chest or the lungs in general goes
to lung.
Answer with JSON only: {"<region>": ["<sentence>", ...], ...}, listing only regions that have sentences."""
FALLBACK = [("abdomen", r"abdom|liver|hepat|gallbladder|spleen|kidney|renal|adrenal|pancrea|stomach|bowel|colon"),
            ("bone", r"\bbones?\b|\bribs?\b|vertebra|spine|stern|clavic|humer|scapul|fractur|chest wall"),
            ("breast", r"breast"), ("esophagus", r"esophag"), ("thyroid", r"thyroid"),
            ("pleura", r"pleura|hydrothorax|pneumothorax"), ("trachea and bronchie", r"trache|main bronch"),
            ("mediastinum", r"mediastin|lymph node"), ("heart", r"\bheart|cardiac|pericard|coronary|\baort")]


def _sentences(report: str) -> list[str]:
    return [s.strip() for s in metric._SENT_SPLIT.split(" ".join(str(report).split())) if s.strip()]


def _core(text: str) -> str:
    """Comparable form of a sentence or clause: no leading "and", no final punctuation, lower case."""
    text = " ".join(str(text).split()).strip().rstrip(".;,").strip()
    text = re.sub(r"^(and|but)\s+", "", text, flags=re.I)
    return text.lower()


def _as_sentence(core_text: str, original: str) -> str:
    """The clause as a standalone sentence in the report's own casing: first letter capitalised, final period."""
    at = original.lower().find(core_text)
    words = original[at:at + len(core_text)] if at >= 0 else core_text
    return words[:1].upper() + words[1:] + "."


def _clauses(sentence: str) -> list[str]:
    return [c for c in (_core(part) for part in re.split(r",\s*", sentence)) if c]


def segment_report(report: str, reply: str | None) -> tuple[dict[str, list[str]], bool]:
    """Region -> standalone sentences from the LLM reply, each a verbatim sentence or clause of the report and none
    repeated across regions (the longest of overlapping parts is kept); uncovered clauses go to a region by keyword,
    else lung. Order inside a region follows the report."""
    from src.common.reports import REGION_ORDER
    text = " ".join(str(report).split())
    low = text.lower()
    found: list[tuple[str, str]] = []           # (region, core)
    parsed = False
    try:
        data = json.loads(reply[reply.find("{"):reply.rfind("}") + 1]) if reply else None
        if isinstance(data, dict):
            parsed = True
            for region, items in data.items():
                region = str(region).strip().lower()
                if region in REGION_ORDER and isinstance(items, list):
                    for item in items:
                        core = _core(item)
                        if core and core in low and all(core != c for _, c in found):
                            found.append((region, core))
    except (ValueError, TypeError):
        parsed = False
    # no words twice: a part that contains a shorter part of another region is split, not repeated (Reg2RG's
    # references give each region its clause); its remaining clauses are recovered below
    found = [(r, c) for r, c in found if not any(c != o and o in c for _, o in found)]
    taken = [c for _, c in found]
    for sentence in _sentences(text):
        run: list[str] = []
        run_region = None
        for clause in _clauses(sentence) + [None]:
            region = None
            if clause is not None and not any(clause in c for c in taken):
                region = next((r for r, words in FALLBACK if re.search(words, clause, re.I)), "lung")
            if run and region != run_region:      # consecutive uncovered clauses of one region form one sentence
                start = low.find(run[0])
                found.append((run_region, low[start:low.find(run[-1], start) + len(run[-1])]))
                taken.extend(run)
                run, run_region = [], None
            if region is not None:
                run.append(clause)
                run_region = region
    groups: dict[str, list[str]] = {r: [] for r in REGION_ORDER}
    for region, core in sorted(found, key=lambda rc: low.find(rc[1])):
        groups[region].append(_as_sentence(core, text))
    return groups, parsed


def segment(args) -> None:
    """Region rows (Anatomy = region) for every training and dev report, appended to train_region_report.csv."""
    from concurrent.futures import ThreadPoolExecutor
    import pandas as pd
    from src.gem import rag
    files = paths.reports_dir()
    target = files / "train_region_report.csv"
    frame = pd.read_csv(target, keep_default_na=False)
    whole = frame[frame["Anatomy"] == ""]
    llm = rag.LLM(paths.data_root() / "segmentation_llm_cache.jsonl", effort=args.reasoning_effort, max_tokens=args.max_tokens)
    llm.cache_path.parent.mkdir(parents=True, exist_ok=True)

    def one(row):
        reply = llm.chat([{"role": "system", "content": SEGMENT_SYSTEM}, {"role": "user", "content": row.Sentence}])
        return row.Volumename, row.Sentence, reply

    with ThreadPoolExecutor(args.concurrency) as pool:
        results = list(pool.map(one, whole.itertuples(index=False)))
    rows, parsed = [], 0
    for volume, report, reply in results:
        groups, ok = segment_report(report, reply)
        parsed += ok
        rows += [(volume, region, " ".join(items)) for region, items in groups.items() if items]
    out = pd.concat([whole, pd.DataFrame(rows, columns=["Volumename", "Anatomy", "Sentence"])], ignore_index=True)
    temporary = target.with_suffix(".csv.tmp")
    out.to_csv(temporary, index=False)
    os.replace(temporary, target)
    record = {"reports": len(results), "replies_parsed": parsed, "region_rows": len(rows), "model": llm.server_model or llm.model,
              "parameters": llm.params(), "prompt_sha256": __import__("hashlib").sha256(SEGMENT_SYSTEM.encode()).hexdigest()}
    (paths.data_root() / "segmentation.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record), flush=True)


# ---- prepare -------------------------------------------------------------------------------------------------
def write_csv(path: Path, header: list[str], rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    os.replace(temporary, path)


def prepare(args) -> None:
    raw = paths.raw_root()
    out = paths.data_root()
    reports = json.loads((raw / paths.dataset_setting("reports")).read_text(encoding="utf-8"))["report"]
    volume_dir = raw / paths.dataset_setting("volumes")
    ids = sorted(int(f.name[:-7]) for f in volume_dir.glob("*.nii.gz") if not f.name.startswith("."))
    if ids != list(range(len(reports))):
        raise SystemExit(f"{len(ids)} volumes vs {len(reports)} reports: volume i must carry report i")
    seed, test_ratio = int(paths.dataset_setting("split_seed", 42)), float(paths.dataset_setting("test_ratio", 0.2))
    test_list = paths.dataset_setting("test_list")
    if test_list:  # the earlier version's 80:20 test split, one "<i>.nii.gz" per line (configs/ctrg_test_volumes.txt)
        test = {int(line.strip().removesuffix(".nii.gz")) for line in paths._resolve(test_list).read_text().splitlines()
                if line.strip()}
    else:
        order = np.random.RandomState(seed).permutation(len(ids))
        test = set(int(i) for i in order[:round(len(ids) * test_ratio)])
    names = {i: volume_id(i, i in test) for i in ids}

    for i in ids:  # RadGenome folder layout: <split>_preprocessed/<patient>/<patient><letter>/<volume>.nii.gz
        name = names[i]
        patient = name.rsplit("_", 2)[0]
        folder = out / ("valid_preprocessed" if i in test else "train_preprocessed") / patient / f"{patient}{LETTER}"
        folder.mkdir(parents=True, exist_ok=True)
        link = folder / f"{name}.nii.gz"
        if not link.is_symlink():
            link.symlink_to(volume_dir / f"{i}.nii.gz")
    files = out / "radgenome_files"
    for prefix, chosen in (("train", [i for i in ids if i not in test]), ("validation", sorted(test))):
        write_csv(files / f"{prefix}_region_report.csv", ["Volumename", "Anatomy", "Sentence"],
                  ([f"{names[i]}.nii.gz", "", " ".join(reports[i].split())] for i in chosen))
        presence = [row for i in chosen for row in presence_rows(names[i], reports[i])]
        write_csv(files / f"{prefix}_vqa_presence.csv", ["Volumename", "Anatomy", "Finding", "Presence"], presence)
        print(f"{prefix}: {len(chosen)} volumes, {len(presence)} presence rows", flush=True)
    write_csv(out / "id_map.csv", ["ctrg_volume", "volume", "split"],
              ([f"{i}.nii.gz", names[i], "test" if i in test else "train"] for i in ids))

    if not args.skip_labels:
        from src.common.metrics import radbert_ce
        model = radbert_ce.load_model("cpu")
        texts = [" ".join(reports[i].split()) for i in ids]
        labels = radbert_ce.predict(texts, model, threads=args.threads)[0]
        row_of = {i: k for k, i in enumerate(ids)}
        for split, chosen in (("train", [i for i in ids if i not in test]), ("valid", sorted(test))):
            write_csv(paths.label_csv(split), ["VolumeName", *radbert_ce.LABELS],
                      ([f"{names[i]}.nii.gz", *map(int, labels[row_of[i]])] for i in chosen))
        prevalence = dict(zip(radbert_ce.LABELS, map(int, labels.sum(0))))
        (out / "labels" / "prevalence.json").write_text(json.dumps(prevalence, indent=1) + "\n")
        print("label positives:", prevalence, flush=True)
    manifest = {"dataset": "CTRG-Chest-548K", "volumes": len(ids), "test": len(test),
                "test_split": test_list or {"split_seed": seed, "test_ratio": test_ratio}, "window": dict(zip(("level", "width"), window())),
                "labels": "RadBERT classifier of Reg2RG on the English report (18 CT-RATE findings)",
                "reference": "whole English report"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")


# ---- pseudo masks --------------------------------------------------------------------------------------------
def masks(args) -> None:
    """Fine (210 x 24x24x12) and coarse (10 x 12x12x6) mask caches for every CTRG volume, predicted by the
    RadGenome-trained 3D encoder and anatomy head, in the layout of the RadGenome reference caches."""
    import torch
    from src.edm.anatomy.model import load_head, predict_masks
    from src.common.reports import read_volume_list
    from src.edm.encoder.extract_features import encode_stages, load_encoder

    source = paths._resolve(paths.dataset_setting("pretrained", "work"))
    resolve = lambda key, default: source / default
    inventory = resolve("inventory", "edm/anatomy_inventory/anatomy_reliability_inventory.csv")
    paths.ANATOMY_INVENTORY.parent.mkdir(parents=True, exist_ok=True)
    if not paths.ANATOMY_INVENTORY.is_file():
        shutil.copyfile(inventory, paths.ANATOMY_INVENTORY)
    device = torch.device("cuda")
    encoder, _ = load_encoder(resolve("encoder", "encoder/best.pt"), device)
    head, post, _ = load_head(resolve("anatomy_head", "anatomy/head.pt"), device)
    volumes = sorted({v.removesuffix(".nii.gz") for s in ("train", "dev", "valid")
                      for v in read_volume_list(paths.SPLITS / f"{s}_volumes.txt")})
    roots = {"fine": paths.FINE_MASKS, "coarse": paths.COARSE_MASKS}
    for root in roots.values():
        root.mkdir(parents=True, exist_ok=True)
    todo = [v for v in volumes if not all((roots[k] / f"{v}.npz").is_file() for k in roots)]
    print(f"{len(volumes)} volumes, {len(todo)} to predict", flush=True)
    with torch.no_grad():
        for start in range(0, len(todo), args.batch):
            names = todo[start:start + args.batch]
            batch = torch.from_numpy(np.stack([np.load(paths.VOLUME_CACHE / f"{v}.npy").astype(np.float32) for v in names]))
            stages = encode_stages(encoder, batch.to(device))
            out = predict_masks(head, stages[3].float(), stages[4].float(), post)
            arrays = {k: v.cpu().numpy() for k, v in out.items()}
            for slot, name in enumerate(names):
                for key, root in roots.items():
                    target = root / f"{name}.npz"
                    temporary = target.with_suffix(".npz.tmp")
                    with temporary.open("wb") as stream:
                        np.savez_compressed(stream, masks=arrays[key][slot].astype(np.float16),
                                            available=arrays[f"{key}_available"][slot])
                    os.replace(temporary, target)
            if (start // args.batch) % 20 == 0:
                print(f"  {start + len(names)}/{len(todo)}", flush=True)
    (paths.FINE_MASKS.parent / "pseudo_masks_manifest.json").write_text(json.dumps(
        {"source": "RadGenome-trained EDM encoder and anatomy head", "checkpoints": str(source),
         "volumes": len(volumes)}, indent=1) + "\n")
    print("done", flush=True)


def main() -> None:
    if paths.DATASET != "ctrg":
        raise SystemExit(f"the config selects dataset {paths.DATASET!r}; set dataset: ctrg")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--skip-labels", action="store_true")
    p.add_argument("--threads", type=int, default=min(32, os.cpu_count() or 1))
    m = sub.add_parser("masks")
    m.add_argument("--batch", type=int, default=4)
    g = sub.add_parser("segment", help="split the training and dev reports into regions with the LLM (CTERG_LLM_*)")
    g.add_argument("--reasoning-effort", default="none")
    g.add_argument("--max-tokens", type=int, default=2048)
    g.add_argument("--concurrency", type=int, default=8)
    args = parser.parse_args()
    {"prepare": prepare, "masks": masks, "segment": segment}[args.command](args)


if __name__ == "__main__":
    main()
