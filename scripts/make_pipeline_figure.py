"""Compose docs/pipeline.png from the real outputs in examples/output."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.image as mpimg
import cv2
import numpy as np


def cutout(iso_path, mask_path):
    iso = cv2.cvtColor(cv2.imread(iso_path), cv2.COLOR_BGR2RGB)
    m = cv2.imread(mask_path, 0)
    h, w = m.shape
    yy, xx = np.mgrid[:h, :w]
    chk = np.where(((yy // 24 + xx // 24) % 2) == 0, 238, 212).astype(np.uint8)
    out = np.dstack([chk] * 3)
    out[m > 0] = iso[m > 0]
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, (91, 75, 219), 5, cv2.LINE_AA)
    return out


def load(path):
    if path == "CUTOUT":
        return cutout(E + "isolated.png", E + "mask.png")
    return mpimg.imread(path)

E = "examples/output/armchair_photo_"
panels = [
    ("examples/armchair_photo.png", "1  INPUT PHOTO", "Isolated product shot\nof the furniture", "ingest"),
    ("CUTOUT", "2  AI SEGMENTATION", "Background removed\n(rembg U²-Net / GrabCut)", "segment"),
    (E + "topview.png", "3  LLM TOP VIEW", "Vision LLM spec → image model\northographic B&W plan", "analyze · generate_topview"),
    (E + "cad_preview.png", "4  CAD OUTPUT", "Vectorized, scaled to mm,\ndimensioned DXF / DWG", "vectorize · qa · export"),
]
ACC, INK, MUTED = "#5b4bdb", "#1d1d29", "#6b6b80"

fig = plt.figure(figsize=(16, 6.2), dpi=150, facecolor="white")
fig.text(0.5, 0.95, "AltoCAD AI — from furniture photo to top-view CAD", ha="center",
         fontsize=20, weight="bold", color=INK)
fig.text(0.5, 0.905, "Orchestrated by a LangGraph state machine with an automated QA ↺ regeneration loop",
         ha="center", fontsize=11.5, color=MUTED)

w, gap, x0, y0, h = 0.2, 0.045, 0.035, 0.22, 0.58
for i, (path, title, sub, node) in enumerate(panels):
    x = x0 + i * (w + gap)
    card = FancyBboxPatch((x, y0 - 0.15), w, h + 0.2, boxstyle="round,pad=0.004,rounding_size=0.012",
                          transform=fig.transFigure, fc="#f7f6fd", ec="#dcd8f5", lw=1.2, zorder=-5)
    fig.add_artist(card)
    ax = fig.add_axes([x + 0.01, y0 - 0.01, w - 0.02, h - 0.06])
    im = load(path); ax.imshow(im, cmap="gray" if im.ndim == 2 else None); ax.set_axis_off(); ax.set_zorder(5)
    fig.text(x + w / 2, y0 + h - 0.02, title, ha="center", fontsize=12.5, weight="bold", color=ACC)
    fig.text(x + w / 2, y0 - 0.075, sub, ha="center", va="center", fontsize=10, color=INK, linespacing=1.3)
    fig.text(x + w / 2, y0 - 0.135, f"node: {node}", ha="center", fontsize=8.8, color=MUTED, family="monospace")
    if i < 3:
        fig.add_artist(FancyArrowPatch((x + w + 0.006, y0 + h / 2 - 0.05), (x + w + gap - 0.006, y0 + h / 2 - 0.05),
                                       transform=fig.transFigure, arrowstyle="-|>", mutation_scale=22,
                                       color=ACC, lw=2.2))
fig.savefig("docs/pipeline.png", facecolor="white")
print("docs/pipeline.png")
