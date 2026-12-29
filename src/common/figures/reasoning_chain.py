"""The reasoning chain of the system as one figure, drawn from one CT's own outputs, in the six steps of the framework
figure: 1 Observe & decide (EDM: encoder, anatomy masks, evidence decisions) -> 2 Write (ECW draft) -> 3 Verify (ECC:
draft vs decisions) -> 4 Complete (ECC completion) -> 5 Edit (ECC consensus edit, the scored report) -> 6 Explain
(GEM-RAG, not scored). Pictures instead of text: the CT and its predicted masks, the evidence as bars and tokens, the
reports as sentence bars, the check as a grid of marks, the explanation as a retrieval -> LLM -> gate pipeline. One
finding is traced in orange through all steps. Landscape, two rows (steps 1-4, 5-6); few words, every text >= 28 viewBox
units (8 pt at 178 mm width).

    python -m src.common.figures.reasoning_chain [--volume <volume>] [--trace Atelectasis]
        [--runs <WORK_ROOT>/examples/qwen_low] [--out <repo>/figures/reasoning_chain/reasoning_chain.html]

Input: <runs>/<volume>/ as written by `python -m src.common.infer --rag` (report.txt, evidence.jsonl, explanation.json,
optional timing.json, intermediate/{narrative,written}.txt and the predicted masks); the CT from the dataset root.
Without --volume: the highest-ranked example of <runs>/../selection.json whose evidence decides the traced finding
present and whose report states it (else the highest-ranked one).
Output: one HTML page with one SVG figure (images embedded) and a caption below it. The figure shows the general
reasoning chain; the CT is only its worked example.
PNG without the caption: python -m src.common.figures.render figures/reasoning_chain/reasoning_chain.html

Global findings in state unknown (src.ecc.decision_rule) are drawn in grey and marked "?" in the check, labelled
"unknown (not stated)".
"""
from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from src.common import clinical_f1 as metric
from src.common import paths
from src.common.data import volume_cache
from src.ecc import consensus
from src.ecc.completion import negated_by_narrative

OR = "#e07b1a"            # traced finding
GREEN, PALE, GREY = "#2f8f63", "#cfe6da", "#c9ccd2"
ADDED, EDITED = "#f2a65a", "#6f9be0"   # sentence added by the completion / by the consensus edit
UNK = "#9aa0aa"           # unknown finding (decision rule): not stated
FS = 28                   # smallest text size (viewBox units; >= 19 per 1,200 of width)
# step colours: (fill, stroke)
STEP = {1: ("#e3ecf9", "#5b7fc0"), 2: ("#dcefe6", "#3c8f6b"), 3: ("#e9e2f4", "#7d5ba6"), 4: ("#f9e6d2", "#cf8a3e"),
        5: ("#fbeee0", "#cf8a3e"), 6: ("#e6f0f6", "#6a8fb0")}
SHORT = {"Medical material": "Device", "Arterial wall calcification": "Art. calc.", "Cardiomegaly": "Cardiomeg.",
         "Pericardial effusion": "Peric. eff.", "Coronary artery wall calcification": "Cor. calc.", "Hiatal hernia": "Hiatal h.",
         "Lymphadenopathy": "Lymphad.", "Emphysema": "Emphysema", "Atelectasis": "Atelect.", "Lung nodule": "Nodule",
         "Lung opacity": "Opacity", "Pulmonary fibrotic sequela": "Fibrosis", "Pleural effusion": "Pleur. eff.",
         "Mosaic attenuation pattern": "Mosaic", "Peribronchial thickening": "Peribr.", "Consolidation": "Consolid.",
         "Bronchiectasis": "Bronchiect.", "Interlobular septal thickening": "Septal th."}
LABEL = {"supported": "#1d7a3e", "weakly_supported": "#c9a227", "contradicted": "#b42318", "unsupported": "#6b4fa0", "contextual": "#c9d0d8"}
# anatomy channels drawn on the CT, large regions first (drawing order), small structures on top
REGIONS = {"lung": "#2f7fd8", "mediastinal tissue": "#e8912d", "abdominal tissue": "#8a6a45", "bone": "#d9b400",
           "clavicle": "#e0609a", "heart": "#d93b3b", "aorta": "#9a46c2", "trachea": "#1fa5a5", "esophagus": "#5ca832"}
DRAW = ["abdominal tissue", "bone", "lung", "mediastinal tissue", "heart", "aorta", "esophagus", "trachea"]
SENT = re.compile(r"(?<=[.?])\s+(?=[A-Z])")


def sentences(text: str) -> list[str]:
    return [s for s in SENT.split(text.strip()) if s]


def uri(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


def rgb_png(rgb: np.ndarray) -> bytes:
    from PIL import Image
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG")
    return buffer.getvalue()


def esc(x) -> str:
    return html.escape(str(x))


def ct_path(volume: str) -> Path:
    patient, letter = re.match(r"(valid_\d+)_([a-z]+)_\d+$", volume).groups()
    return paths.data_root() / "valid_preprocessed" / patient / f"{patient}{letter}" / f"{volume}.nii.gz"


def view(array: np.ndarray, plane: str, index: int) -> np.ndarray:
    """2D slice in radiological display: patient right on the left, anterior / superior up (RAS volume)."""
    return np.take(array, index, axis={"axial": 2, "coronal": 1, "sagittal": 0}[plane]).T[::-1, ::-1]


def upsampled_masks(npz: Path, inventory: Path) -> dict[str, np.ndarray]:
    """The anatomy head's 24x24x12 predictions on the CT grid."""
    from scipy.ndimage import zoom
    names = [row["anatomy"] for row in csv.DictReader(inventory.open())]
    with np.load(npz) as archive:
        grid = archive["masks"].astype(np.float32)
    factors = [t / s for t, s in zip(volume_cache.TARGET_SHAPE, grid.shape[1:])]
    return {name: zoom(grid[names.index(name)], factors, order=1) for name in REGIONS}


def face(ct: np.ndarray, masks: dict, plane: str, index: int, size: tuple[int, int], names=DRAW) -> np.ndarray:
    """RGB face image: CT slice (wide window) with each mask filled translucently and outlined in its colour."""
    from scipy.ndimage import binary_erosion, zoom
    cut = view(ct, plane, index)
    f = (size[0] / cut.shape[0], size[1] / cut.shape[1])
    gray = np.clip((zoom(cut, f, order=1) + 1.0) / 1.35, 0, 1)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    for name in names:
        m = zoom(view(masks[name], plane, index), f, order=1) > 0.5
        if not m.any():
            continue
        c = np.array([int(REGIONS[name][i:i + 2], 16) / 255 for i in (1, 3, 5)])
        rgb[m] = 0.62 * rgb[m] + 0.38 * c
        rgb[m & ~binary_erosion(m, iterations=2)] = c
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def cube(ct: np.ndarray, masks: dict, names=DRAW) -> tuple[bytes, dict]:
    """Oblique cube: front = coronal, top = axial, right = sagittal (the patient's left side)."""
    from PIL import Image, ImageDraw
    trachea, heart = masks["trachea"] > 0.5, masks["heart"] > 0.5
    cuts = {"coronal": int(round(np.argwhere(trachea)[:, 1].mean())),
            "axial": int(round(np.argwhere(heart)[:, 2].mean())) + 6,
            "sagittal": int(round(np.argwhere(heart)[:, 0].mean()))}
    W = H = 420
    dx, dy = 190, 130
    front = Image.fromarray(face(ct, masks, "coronal", cuts["coronal"], (H, W), names))
    top = Image.fromarray(face(ct, masks, "axial", cuts["axial"], (W, W), names)[::-1].copy())       # anterior edge nearest
    side = Image.fromarray(face(ct, masks, "sagittal", cuts["sagittal"], (H, W), names))             # anterior edge at the front
    canvas = Image.new("RGBA", (W + dx + 20, H + dy + 20), (255, 255, 255, 0))
    ox, oy = 10, dy + 10

    def paste(img, p0, px, py):
        """Map img's (0,0)->p0, (w,0)->p0+px, (0,h)->p0+py (affine), onto the canvas."""
        w, h = img.size
        inv = np.linalg.inv(np.array([[px[0] / w, py[0] / h], [px[1] / w, py[1] / h]]))
        c = -inv @ np.array(p0, float)
        coeffs = (inv[0, 0], inv[0, 1], c[0], inv[1, 0], inv[1, 1], c[1])
        canvas.alpha_composite(img.convert("RGBA").transform(canvas.size, Image.AFFINE, coeffs, resample=Image.BICUBIC))

    paste(top, (ox + dx, oy - dy), (W, 0), (-dx, dy))
    paste(side, (ox + W, oy), (dx, -dy), (0, H))
    paste(front, (ox, oy), (W, 0), (0, H))
    draw = ImageDraw.Draw(canvas)
    for a, b in [((ox, oy), (ox + W, oy)), ((ox + W, oy), (ox + W, oy + H)), ((ox + W, oy), (ox + W + dx, oy - dy)),
                 ((ox, oy), (ox + dx, oy - dy)), ((ox + dx, oy - dy), (ox + W + dx, oy - dy)),
                 ((ox + W + dx, oy - dy), (ox + W + dx, oy + H - dy)), ((ox + W, oy + H), (ox + W + dx, oy + H - dy)),
                 ((ox, oy), (ox, oy + H)), ((ox, oy + H), (ox + W, oy + H))]:
        draw.line([a, b], fill=(60, 60, 60, 255), width=2)
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    return buffer.getvalue(), cuts


class Svg:
    def __init__(self):
        self.parts = []

    def add(self, s: str):
        self.parts.append(s)

    def text(self, x, y, s, size=FS, anchor="start", weight=400, fill="#111", italic=False, family="serif"):
        assert size >= FS, s
        font = "Arial,Helvetica,sans-serif" if family == "sans" else "'Libertinus Serif','Times New Roman',serif"
        style = " font-style='italic'" if italic else ""
        self.add(f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' text-anchor='{anchor}' font-weight='{weight}' fill='{fill}' "
                 f"font-family=\"{font}\"{style}>{s}</text>")

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=1, rx=0, dash=None):
        d = f" stroke-dasharray='{dash}'" if dash else ""
        self.add(f"<rect x='{x:.1f}' y='{y:.1f}' width='{w:.1f}' height='{h:.1f}' rx='{rx}' fill='{fill}' stroke='{stroke}' stroke-width='{sw}'{d}/>")

    def image(self, x, y, w, h, href):
        self.add(f"<image x='{x:.1f}' y='{y:.1f}' width='{w:.1f}' height='{h:.1f}' href='{href}' preserveAspectRatio='xMidYMid meet'/>")

    def arrow(self, x1, y1, x2, y2, color="#333", sw=2.2):
        self.add(f"<line x1='{x1:.1f}' y1='{y1:.1f}' x2='{x2:.1f}' y2='{y2:.1f}' stroke='{color}' stroke-width='{sw}' marker-end='url(#ah)'/>")

    def path(self, d, color="#333", sw=2.5):
        self.add(f"<path d='{d}' fill='none' stroke='{color}' stroke-width='{sw}' marker-end='url(#ah)'/>")

    # icons -------------------------------------------------------------------------------------------------
    def check(self, cx, cy, r, ok: bool, traced=False):
        stroke = OR if traced else ("#2f8f63" if ok else "#d0742a")
        self.add(f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='{r}' fill='{'#e3f4e8' if ok else '#fde3cc'}' stroke='{stroke}' stroke-width='{3.2 if traced else 1.6}'/>")
        if ok:
            self.add(f"<path d='M{cx - r * .45:.1f},{cy:.1f} l{r * .32:.1f},{r * .35:.1f} l{r * .6:.1f},{-r * .7:.1f}' fill='none' "
                     f"stroke='#1d7a3e' stroke-width='{max(1.8, r / 7):.1f}' stroke-linecap='round'/>")
        else:
            d = r * .38
            self.add(f"<path d='M{cx - d:.1f},{cy - d:.1f} L{cx + d:.1f},{cy + d:.1f} M{cx + d:.1f},{cy - d:.1f} L{cx - d:.1f},{cy + d:.1f}' "
                     f"stroke='#c05a00' stroke-width='{max(1.8, r / 7):.1f}' stroke-linecap='round'/>")

    def unknown(self, cx, cy, r, traced=False):
        self.add(f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='{r}' fill='#eceef1' stroke='{OR if traced else UNK}' stroke-width='{3.2 if traced else 1.6}' stroke-dasharray='5 3'/>")
        self.add(f"<text x='{cx:.1f}' y='{cy + FS * .36:.1f}' font-size='{FS}' text-anchor='middle' font-weight='700' fill='#5c626c' "
                 f"font-family='Arial,Helvetica,sans-serif'>?</text>")

    def doc(self, x, y, w, h, stroke="#555"):
        f = 16
        self.add(f"<path d='M{x},{y} h{w - f} l{f},{f} v{h - f} h{-w} z' fill='#fff' stroke='{stroke}' stroke-width='1.8'/>"
                 f"<path d='M{x + w - f},{y} v{f} h{f}' fill='none' stroke='{stroke}' stroke-width='1.3'/>")

    def docs(self, x, y, n=3, stroke="#8a6a45"):
        for i in range(n):
            self.doc(x + 9 * i, y + 9 * i, 40, 50, stroke)
            for j in range(3):
                self.rect(x + 9 * i + 7, y + 9 * i + 20 + 8 * j, 22, 3.5, "#d9c8b3", rx=1.5)

    def lock(self, x, y, color=OR):
        self.add(f"<path d='M{x + 5},{y + 11} v-5 a7,7 0 0 1 14,0 v5' fill='none' stroke='{color}' stroke-width='2.6'/>"
                 f"<rect x='{x}' y='{y + 11}' width='24' height='18' rx='3' fill='{color}'/>")

    def book(self, x, y, color="#6b4fa0"):
        self.add(f"<path d='M{x},{y + 4} q14,-6 26,0 v30 q-12,-6 -26,0 z M{x + 26},{y + 4} q12,-6 26,0 v30 q-14,-6 -26,0 z' "
                 f"fill='#f4effb' stroke='{color}' stroke-width='1.8'/>")

    def bubble(self, x, y, w=70, h=46, color="#555"):
        self.add(f"<path d='M{x + 8},{y} h{w - 16} q8,0 8,8 v{h - 16} q0,8 -8,8 h{-w + 30} l-10,10 l2,-10 h-6 q-8,0 -8,-8 v{-h + 16} q0,-8 8,-8 z' "
                 f"fill='#fff' stroke='{color}' stroke-width='2'/>")
        for i in range(3):
            self.add(f"<circle cx='{x + w / 2 - 13 + 13 * i}' cy='{y + h / 2 - 4}' r='4' fill='{color}'/>")

    def shield(self, x, y, color="#1d7a3e"):
        self.add(f"<path d='M{x + 24},{y} l22,8 v14 q0,19 -22,28 q-22,-9 -22,-28 v-14 z' fill='#e3f4e8' stroke='{color}' stroke-width='2.2'/>"
                 f"<path d='M{x + 14},{y + 24} l8,8 l13,-15' fill='none' stroke='{color}' stroke-width='3.2' stroke-linecap='round'/>")

    def person(self, x, y, color="#b8336a"):
        self.add(f"<circle cx='{x + 15}' cy='{y + 10}' r='9' fill='{color}'/><path d='M{x},{y + 42} q0,-20 15,-20 q15,0 15,20 z' fill='{color}'/>")

    def layers(self, x, y, color="#7d5ba6"):
        for i in range(4):
            self.rect(x + 9 - 3 * i, y + 3 * i, 136, 66, "#efe8f8", color, 1.8, 8)
        self.text(x + 68, y + 46, "BioGPT", FS, "middle", 700, color)

    def flame(self, x, y, k=1.25):
        self.add(f"<path transform='translate({x},{y}) scale({k})' d='M0,0 q7,8 3,14 q6,-2 5,-9 q6,7 1,15 q-5,5 -10,3 q-7,-3 -5,-12 q2,-5 6,-11 z' fill='#e8590c'/>")

    def snow(self, x, y, color="#2f6fd6"):
        for a in (0, 60, 120):
            r = np.radians(a)
            self.add(f"<line x1='{x - 9 * np.cos(r):.1f}' y1='{y - 9 * np.sin(r):.1f}' x2='{x + 9 * np.cos(r):.1f}' y2='{y + 9 * np.sin(r):.1f}' "
                     f"stroke='{color}' stroke-width='2.4'/>")

    def clock(self, x, y, label):
        self.add(f"<circle cx='{x}' cy='{y}' r='11' fill='#fff' stroke='#333' stroke-width='1.6'/><path d='M{x},{y - 6} v6 h5' fill='none' stroke='#333' stroke-width='1.6'/>")
        self.text(x + 17, y + 7, label, FS, weight=700, family="sans")

    def panel(self, n, x, y, w, h, verb, module, dashed=False):
        fill, stroke = STEP[n]
        self.rect(x, y, w, h, fill, stroke, 2.2, 14, "8 6" if dashed else None)
        self.add(f"<circle cx='{x + 30}' cy='{y + 32}' r='20' fill='#111'/>")
        self.text(x + 30, y + 42, str(n), FS, "middle", 700, "#fff", family="sans")
        self.text(x + 60, y + 44, f"{verb} <tspan fill='{stroke}' font-size='{FS}'>· {module}</tspan>", FS + 4, weight=700)

    def sentence_bars(self, x, y, w, items, row=12, gap=6, height=None):
        """items: (fraction of width, fill, outline or None) -> bars that wrap like lines of text; returns the bottom y.
        With height: rows and gaps shrink so that all lines fit in it."""
        if height:
            lines, cx = 1, x
            for frac, _, _ in items:
                bw = max(18.0, frac * w)
                if cx + bw > x + w + 0.1:
                    lines, cx = lines + 1, x
                cx += bw
            scale = min(1.0, (height + gap) / (lines * (row + gap)))
            row, gap = row * scale, gap * scale
        cx, cy = x, y
        for frac, colour, outline in items:
            bw = max(18.0, frac * w)
            if cx + bw > x + w + 0.1:
                cx, cy = x, cy + row + gap
            self.rect(cx, cy, bw - 4, row, colour, outline or "none", 3 if outline else 0, 3)
            cx += bw
        return cy + row


def build(volume: str, trace: str, runs: Path, inventory: Path, out: Path) -> Path:
    run = runs / volume
    records = [json.loads(line) for line in (run / "evidence.jsonl").read_text().splitlines() if line.strip()]
    narrative = (run / "intermediate" / "narrative.txt").read_text().strip()
    written = (run / "intermediate" / "written.txt").read_text().strip()
    report = (run / "report.txt").read_text().strip()
    bundle = json.loads((run / "explanation.json").read_text(encoding="utf-8"))
    timing = json.loads((run / "timing.json").read_text()) if (run / "timing.json").is_file() else None
    chosen = json.loads(consensus.CONFIG.read_text()) if consensus.CONFIG.is_file() else {}
    ct = volume_cache.resample(ct_path(volume)).astype(np.float32)
    masks = upsampled_masks(run / "intermediate" / "masks" / "region_fine_masks_24x24x12" / f"{volume}.npz", inventory)

    glob = [r for r in records if r["anatomy"] is None]
    regions = [r for r in records if r["anatomy"] is not None]
    present = {r["finding"] for r in glob if r["state"] == "present"}
    unknown = {r["finding"] for r in glob if r["state"] == "unknown"}
    stated, denied = metric.label_text(narrative), negated_by_narrative(narrative)
    missing = [f for f in metric.LABELS if f in present and stated.get(f) != 1 and f not in denied]
    conflict = [f for f in metric.LABELS if f not in present and f not in unknown and stated.get(f) == 1]
    agree = 18 - len(missing) - len(conflict) - len(unknown)
    states = lambda t: {f for f, v in metric.label_text(t).items() if v == 1}
    stating = lambda t: bool(states(t) & present)
    tracing = lambda t: trace in states(t)
    s_narr, s_written, s_report = sentences(narrative), sentences(written), sentences(report)
    completed = [t for t in s_written if t not in s_narr]                       # stated by the completion
    dropped = sum((Counter(s_narr) - Counter(s_written)).values())              # repeats dropped
    edit_added = [t for t in s_report if t not in s_written]
    edit_removed = sum((Counter(s_written) - Counter(s_report)).values())
    kept_order = [t for t in s_report if t in s_written]
    reordered = kept_order != [t for t in s_written if t in kept_order]
    bar = lambda t: min(1.0, len(t) / 140)

    plain_cube, _ = cube(ct, masks, names=())
    mask_cube, cuts = cube(ct, masks)
    crop = lambda a, n: uri(rgb_png(face(ct, masks, "axial", int(np.argmax((masks[a] > 0.5).sum((0, 1)))), (n, n), names=(a,))))
    trace_region = next((r["anatomy"] for r in regions if r["finding"] == trace), "lung")
    short = SHORT.get(trace, trace).lower()

    W, H = 1810, 1070
    PW, R1, R2, PH = 437, 10, 530, 480          # panel width, row tops, panel height
    X = [10, 461, 912, 1363]
    s = Svg()
    s.add(f"<defs><marker id='ah' viewBox='0 0 10 10' refX='8' refY='5' markerWidth='5' markerHeight='5' orient='auto-start-reverse'>"
          f"<path d='M0,0 L10,5 L0,10 z' fill='#333'/></marker></defs>")

    # ---- 1 Observe & decide: CT -> anatomy masks -> pooled, calibrated findings = evidence E -----------------------
    x0, y0 = X[0], R1
    s.panel(1, x0, y0, PW, PH, "Observe & decide", "EDM")
    s.image(x0 + 10, y0 + 66, 130, 118, uri(plain_cube))
    s.arrow(x0 + 140, y0 + 125, x0 + 166, y0 + 125, sw=3)
    s.image(x0 + 170, y0 + 66, 130, 118, uri(mask_cube))
    s.image(x0 + 318, y0 + 70, 100, 100, crop(trace_region, 200))
    s.rect(x0 + 314, y0 + 66, 108, 108, "none", OR, 3.5, 8)
    s.rect(x0 + 24, y0 + 194, 389, 44, "#fff", STEP[1][1], 1.8, 12)
    s.snow(x0 + 32, y0 + 196)        # frozen / trained badges on the box corners, clear of the text
    s.text(x0 + 218, y0 + 226, "encoder → masks → pooling", FS, "middle", 700)
    s.flame(x0 + 400, y0 + 180, 1.0)
    rows = sorted(glob, key=lambda r: -r["calibrated_probability"])
    bx, base, hmax = x0 + 172, y0 + 408, 140
    for i, r in enumerate(rows):
        on, tr = r["state"] == "present", r["finding"] == trace
        h = hmax * r["calibrated_probability"]
        s.rect(bx + i * 14, base - h, 11, h, UNK if r["state"] == "unknown" else (GREEN if on else "#a9d3bd"), rx=2)
        if tr:
            s.rect(bx + i * 14 - 3, base - h - 3, 17, h + 6, "none", OR, 3, 3)
            label = f"{short} {r['calibrated_probability']:.2f}"
            right = bx + i * 14 + 30 + 14 * len(label) <= x0 + PW - 4
            s.text(bx + i * 14 + (30 if right else 14), base - h + 6 if right else base - hmax - 8, label, FS,
                   "start" if right else "middle", 700, OR)   # above the bars when it does not fit on the right
    s.add(f"<line x1='{bx - 6}' y1='{base - hmax / 2}' x2='{bx + 18 * 14}' y2='{base - hmax / 2}' stroke='#111' stroke-width='2' stroke-dasharray='6 4'/>")
    s.text(bx + 18 * 14 + 6, base - hmax / 2 + 9, "τ", FS, italic=True)
    s.add(f"<line x1='{bx - 6}' y1='{base}' x2='{bx + 18 * 14}' y2='{base}' stroke='#555' stroke-width='1.5'/>")
    s.image(x0 + 20, y0 + 270, 124, 124, crop(trace_region, 248))
    s.rect(x0 + 16, y0 + 266, 132, 132, "none", OR, 3.5, 8)
    tx, ty = x0 + 54, y0 + 428
    s.text(tx - 12, ty + 25, "E", FS + 4, "end", 700, italic=True)
    for i, r in enumerate(records):
        s.rect(tx + i * 13, ty, 10, 32, UNK if r["state"] == "unknown" else (GREEN if r["state"] == "present" else PALE), rx=2)
        if r["finding"] == trace and r["anatomy"] is None:
            s.rect(tx + i * 13 - 3, ty - 3, 16, 38, "none", OR, 3, 3)
    s.text(tx + 25 * 13 + 8, ty + 25, f"{sum(r['state'] == 'present' for r in records)}", FS, weight=700, fill=GREEN)

    # ---- 2 Write: E + text + exemplar -> BioGPT -> draft -------------------------------------------------------------
    x0, y0 = X[1], R1
    s.panel(2, x0, y0, PW, PH, "Write", "ECW")
    for i, r in enumerate(records):
        s.rect(x0 + 24 + i * 9, y0 + 82, 7, 30, UNK if r["state"] == "unknown" else (GREEN if r["state"] == "present" else PALE), rx=2)
    s.rect(x0 + 258, y0 + 82, 70, 30, "#f6f1fc", STEP[3][1], 1.4, 8)
    s.text(x0 + 293, y0 + 106, "text", FS, "middle", fill="#4b2f78", italic=True)
    s.doc(x0 + 344, y0 + 70, 46, 56, STEP[3][1])
    for j in range(3):
        s.rect(x0 + 352, y0 + 92 + j * 9, 24, 4, "#cdbfe3", rx=2)
    s.arrow(x0 + 100, y0 + 124, x0 + 100, y0 + 168, sw=3)
    s.layers(x0 + 24, y0 + 176)
    s.flame(x0 + 158, y0 + 166)
    s.arrow(x0 + 176, y0 + 212, x0 + 204, y0 + 212, sw=3)
    dx_, dy_ = x0 + 210, y0 + 140
    s.doc(dx_, dy_, 210, 270, STEP[3][1])
    end = s.sentence_bars(dx_ + 16, dy_ + 26, 172, [(bar(t), GREEN if stating(t) else GREY, None) for t in s_narr],
                          height=270 - 26 - (70 if trace in missing else 16))
    if trace in missing:
        s.rect(dx_ + 4, end + 18, 200, 36, "none", OR, 3, 6, "7 4")
        s.text(dx_ + 104, end + 44, f"{trace.lower()} omitted", FS, "middle", 700, OR)
    s.text(x0 + 100, y0 + 330, "draft", FS, "middle", italic=True)
    s.text(x0 + 100, y0 + 364, "R₀", FS + 2, "middle", 700, italic=True)

    # ---- 3 Verify: R0 against E, per finding -------------------------------------------------------------------------
    x0, y0 = X[2], R1
    s.panel(3, x0, y0, PW, PH, "Verify", "ECC")
    s.text(x0 + 218, y0 + 106, f"<tspan fill='#1d7a3e'>{agree}/18 ✓</tspan>   <tspan fill='#c05a00'>{len(missing)} ✗</tspan>"
           + (f"   <tspan fill='#5c626c'>{len(unknown)} ?</tspan>" if unknown else ""), FS + 6, "middle", 700)
    for i, f in enumerate(metric.LABELS):
        cx, cy = x0 + 54 + (i % 6) * 66, y0 + 170 + (i // 6) * 74
        if f in unknown:
            s.unknown(cx, cy, 25, f == trace)
        else:
            s.check(cx, cy, 25, f not in missing and f not in conflict, f == trace)
    if unknown:
        s.unknown(x0 + 50, y0 + 384, 15)
        s.text(x0 + 76, y0 + 394, "unknown (not stated)", FS, weight=700, fill="#5c626c")
    s.check(x0 + 50, y0 + 424, 15, False, True)
    s.text(x0 + 76, y0 + 434, f"{short}: in E, not in R₀", FS, weight=700, fill=OR)

    # ---- 4 Revise: state the missing findings ------------------------------------------------------------------------
    x0, y0 = X[3], R1
    s.panel(4, x0, y0, PW, PH, "Complete", "ECC")
    dx_, dy_ = x0 + 24, y0 + 84
    s.doc(dx_, dy_, 250, 300, STEP[4][1])
    s.sentence_bars(dx_ + 16, dy_ + 26, 212, [
        (bar(t), ADDED if t in completed else (GREEN if stating(t) else GREY), OR if (t in completed and tracing(t)) else None)
        for t in s_written], height=300 - 26 - 16)
    s.text(x0 + 350, y0 + 190, f"+{len(completed)}", 56, "middle", 700, ADDED)
    s.text(x0 + 350, y0 + 226, "stated", FS, "middle", italic=True)
    s.text(x0 + 350, y0 + 330, f"−{dropped}", 56, "middle", 700, "#8c9099")
    s.text(x0 + 350, y0 + 366, "repeats", FS, "middle", italic=True)

    # ---- 5 Edit: consensus edit towards the K nearest training reports -> scored R -----------------------------------
    x0, y0 = X[0], R2
    s.panel(5, x0, y0, PW, PH, "Edit", "ECC")
    s.docs(x0 + 30, y0 + 96)
    s.text(x0 + 66, y0 + 214, f"K<tspan font-size='20' dy='6'>c</tspan><tspan dy='-6'> = {chosen.get('k', 'K')}</tspan>", FS, "middle", 700)
    s.lock(x0 + 50, y0 + 270)
    s.text(x0 + 66, y0 + 336, "locks", FS, "middle", 700, OR)
    s.arrow(x0 + 120, y0 + 200, x0 + 156, y0 + 200, sw=3)
    dx_, dy_ = x0 + 164, y0 + 84
    s.doc(dx_, dy_, 252, 300, STEP[5][1])
    s.sentence_bars(dx_ + 16, dy_ + 26, 214, [
        (bar(t), EDITED if t in edit_added else (GREEN if stating(t) else GREY), OR if tracing(t) else None) for t in s_report],
        height=300 - 26 - 16)
    s.add(f"<g transform='rotate(-10 {dx_ + 196} {dy_ + 290})'><rect x='{dx_ + 116}' y='{dy_ + 266}' width='160' height='48' rx='7' fill='#fff' "
          f"stroke='#2f5ea8' stroke-width='3.5'/><text x='{dx_ + 196}' y='{dy_ + 301}' font-size='{FS + 2}' text-anchor='middle' font-weight='700' "
          f"fill='#2f5ea8' font-family='Arial,sans-serif'>SCORED</text></g>")
    s.text(x0 + 290, y0 + 452, f"+{len(edit_added)}  −{edit_removed}" + ("  ⇅" if reordered else ""), FS + 2, "middle", 700, "#2f5ea8")
    if timing:
        s.clock(x0 + 40, y0 + 446, f"{timing['ready_seconds']['report']:.1f} s")

    # ---- 6 Explain: GEM-RAG, not scored ------------------------------------------------------------------------------
    x0, y0, w6, shift = X[1], R2, 1339, 225
    s.panel(6, x0, y0, w6, PH, "Explain", "GEM", dashed=True)
    s.text(x0 + w6 - 20, y0 + 42, "not scored", FS, "end", italic=True, fill="#555")
    x0 += shift
    sents = bundle["sentences"]
    lab = lambda t: t["claims"][0]["label"] if t["claims"] else "contextual"
    sx, sw_ = x0 + 24, 840 / len(sents)
    target = next((t for t in sents if any(c["finding"] == trace for c in t["claims"])), None)
    for i, t in enumerate(sents):
        s.rect(sx + i * sw_, y0 + 76, sw_ - 5, 34, LABEL[lab(t)], OR if t is target else "none", 3.5 if t is target else 0, 5)
    counts, lx = bundle["label_counts"], x0 + 24
    for key, name in (("supported", "supported"), ("weakly_supported", "weak"), ("contradicted", "contradicted"),
                      ("unsupported", "unsupported"), ("contextual", "no finding")):
        if counts[key]:
            s.rect(lx, y0 + 132, 24, 24, LABEL[key], rx=4)
            s.text(lx + 32, y0 + 153, f"{name} {counts[key]}", FS)
            lx += 60 + 14.5 * len(f"{name} {counts[key]}")
    if target:
        c = next(c for c in target["claims"] if c["finding"] == trace)
        e = next((e for e in bundle["rag"]["explanations"] if e["sentence_index"] == target["index"]), {})
        eid = next((i for i in e.get("citations", []) if i.startswith("E")), "E")
        kid = next((i for i in e.get("citations", []) if i.startswith("K")), None)
        ky = y0 + 200
        words = target["text"].rstrip(".").split()
        s.text(x0 + 24, ky + 6, esc(f"“…{' '.join(words[-4:])}.”" if len(words) > 4 else f"“{target['text']}”"), FS, weight=700, fill=OR)
        s.image(x0 + 24, ky + 34, 112, 112, crop(trace_region, 224))
        s.rect(x0 + 20, ky + 30, 120, 120, "none", OR, 3.5, 8)
        s.text(x0 + 80, ky + 184, f"p {c['calibrated_probability']:.2f}", FS, "middle", 700, GREEN)
        s.book(x0 + 168, ky + 62)
        s.text(x0 + 194, ky + 136, "KB", FS, "middle", 700, "#6b4fa0")
        s.text(x0 + 140, ky + 222, f"[{eid}] [{kid or 'K'}]", FS, "middle", 700, "#555")
        s.arrow(x0 + 240, ky + 90, x0 + 286, ky + 90, sw=3)
        s.bubble(x0 + 294, ky + 60)
        s.text(x0 + 329, ky + 184, "LLM", FS, "middle", 700)
        s.arrow(x0 + 378, ky + 90, x0 + 424, ky + 90, sw=3)
        s.shield(x0 + 432, ky + 62, "#1d7a3e" if not e.get("gate_reasons") else "#b42318")
        s.text(x0 + 456, ky + 184, "gate", FS, "middle", 700)
        s.arrow(x0 + 498, ky + 90, x0 + 544, ky + 90, sw=3)
        s.doc(x0 + 552, ky + 56, 56, 72, "#b8336a")
        for j in range(4):
            s.rect(x0 + 561, ky + 80 + j * 11, 36 - (j % 2) * 10, 5, "#e9a7c4", rx=2)
        s.person(x0 + 624, ky + 70)
        s.text(x0 + 616, ky + 184, "cited", FS, "middle", 700, "#b8336a")
        s.rect(x0 + 680, ky + 70, 180, 40, "#e3f4e8" if c["label"] == "supported" else "#fff7da", LABEL[c["label"]], 2.5, 20)
        s.text(x0 + 770, ky + 99, c["label"].replace("_", " "), FS, "middle", 700, LABEL[c["label"]])
        kept = sum(x["source"] == "llm" for x in bundle["rag"]["explanations"])
        s.text(x0 + 770, ky + 184, f"{kept}/{len(bundle['rag']['explanations'])} pass", FS, "middle", fill="#333")

    # ---- flow and key ------------------------------------------------------------------------------------------------
    for x in (447, 898, 1349):
        s.arrow(x + 1, R1 + PH / 2, x + 12, R1 + PH / 2, sw=3.5)
    s.arrow(447 + 1, R2 + PH / 2, 447 + 12, R2 + PH / 2, sw=3.5)
    s.path(f"M1581,{R1 + PH + 2} C1581,{R1 + PH + 24} 228,{R2 - 26} 228,{R2 - 3}", sw=3.5)
    ky, lx = H - 24, 14
    for colour, name in ((GREEN, "present finding"), (GREY, "other sentence"), (ADDED, "added by complete"), (EDITED, "added by edit")):
        s.rect(lx, ky - 20, 40, 20, colour, rx=4)
        s.text(lx + 50, ky, name, FS)
        lx += 80 + 14 * len(name)
    s.rect(lx, ky - 22, 40, 24, "none", OR, 3.5, 5)
    s.text(lx + 50, ky, f"{esc(trace.lower())} (traced)", FS, weight=700, fill=OR)
    lx += 90 + 14.5 * len(f"{trace} (traced)")
    s.snow(lx + 10, ky - 10)
    s.text(lx + 28, ky, "frozen", FS)
    s.flame(lx + 130, ky - 24)
    s.text(lx + 156, ky, "trained", FS)
    svg = (f"<svg class='fig' viewBox='0 0 {W} {H}' xmlns='http://www.w3.org/2000/svg' role='img' "
           f"aria-label='Reasoning chain of the system in six steps'>{''.join(s.parts)}</svg>")
    caption = ("<b>Reasoning chain of the system</b> in the six steps of the framework figure, shown on one validation CT "
               f"({esc(volume)}) with the system's own outputs. (1) EDM predicts the anatomy masks from the CT, pools the encoder features inside them "
               f"and calibrates the 18 findings (and 7 region pairs) into the evidence E. (2) The writer drafts R₀ from E, the present findings "
               f"as text and the exemplar. (3) ECC compares R₀ with E ({agree}/18 agree"
               + (f", {len(unknown)} unknown, not stated" if unknown else "") + f"). (4) It states each missing finding with the "
               "training reports' most frequent sentence for it, in its region, and drops repeated sentences. (5) Its consensus edit "
               f"adds and removes sentences towards the {chosen.get('k', 'K')} training reports nearest to the CT under evidence locks and "
               "reorders them, giving the scored report R. (6) GEM labels every sentence against E and has a local LLM write a cited "
               f"explanation, checked by a faithfulness gate (not scored). Orange traces {esc(trace.lower())} through the steps. "
               f"Cube cuts: coronal {cuts['coronal']}, axial {cuts['axial']}, sagittal {cuts['sagittal']}. GEM labels describe agreement "
               "with the model's own evidence, not clinical correctness.")
    page = f"""<!doctype html><html lang='en' data-theme='light'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>
<title>Reasoning Chain</title><style>html,body{{margin:0;background:#fff;color:#111}}body{{font:15px/1.45 'Libertinus Serif','Times New Roman',serif}}
.wrap{{max-width:1260px;margin:0 auto;padding:12px 16px 24px}}svg.fig{{width:100%;height:auto;display:block}}.cap{{color:#222;margin:10px 0 0}}</style></head>
<body><div class='wrap'>
{svg}
<p class='cap'>{caption}</p></div></body></html>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


def default_volume(runs: Path, trace: str) -> str:
    selected = json.loads((runs.parent / "selection.json").read_text())["selected"]
    for volume in selected:
        run = runs / volume
        if not (run / "evidence.jsonl").is_file():
            continue
        records = [json.loads(line) for line in (run / "evidence.jsonl").read_text().splitlines() if line.strip()]
        present = any(r["anatomy"] is None and r["finding"] == trace and r["state"] == "present" for r in records)
        if present and metric.label_text((run / "report.txt").read_text()).get(trace) == 1:
            return volume
    return next(v for v in selected if (runs / v / "evidence.jsonl").is_file())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--volume", default=None, help="default: see the module docstring")
    parser.add_argument("--trace", default="Atelectasis", help="finding traced in orange through the steps")
    parser.add_argument("--runs", type=Path, default=paths.WORK_ROOT / "examples" / "qwen_low")
    parser.add_argument("--inventory", type=Path, default=paths.ANATOMY_INVENTORY)
    parser.add_argument("--out", type=Path, default=paths.REPO_ROOT / "figures" / "reasoning_chain" / "reasoning_chain.html")
    args = parser.parse_args()
    volume = args.volume or default_volume(args.runs, args.trace)
    print(build(volume, args.trace, args.runs, args.inventory, args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
