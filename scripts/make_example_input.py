"""Render a synthetic 'isolated product shot' of an armchair for the README demo."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

LIGHT = np.array([0.4, -0.6, 0.9]); LIGHT /= np.linalg.norm(LIGHT)


def box(x, y, z, w, d, h):
    v = np.array([[x, y, z], [x + w, y, z], [x + w, y + d, z], [x, y + d, z],
                  [x, y, z + h], [x + w, y, z + h], [x + w, y + d, z + h], [x, y + d, z + h]])
    f = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]]
    return [v[i] for i in f]


def shade(faces, base):
    cols = []
    for q in faces:
        n = np.cross(q[1] - q[0], q[2] - q[0]); n = n / (np.linalg.norm(n) + 1e-9)
        k = 0.45 + 0.55 * abs(float(n @ LIGHT))
        cols.append(np.clip(np.array(base) * k, 0, 1))
    return cols


fabric, wood = (0.36, 0.52, 0.55), (0.45, 0.30, 0.18)
W, D = 850, 820
parts = [
    (box(60, 40, 120, W - 120, D - 80, 160), fabric),        # base
    (box(170, 150, 280, W - 340, D - 210, 120), (0.42, 0.60, 0.63)),  # seat cushion
    (box(60, D - 210, 280, W - 120, 170, 520), fabric),      # backrest
    (box(60, 40, 280, 130, D - 80, 300), fabric),            # left arm
    (box(W - 190, 40, 280, 130, D - 80, 300), fabric),       # right arm
]
for lx in (80, W - 120):
    for ly in (60, D - 100):
        parts.append((box(lx, ly, 0, 40, 40, 120), wood))    # legs

fig = plt.figure(figsize=(8, 7), dpi=150)
ax = fig.add_subplot(111, projection="3d")
for faces, col in parts:
    ax.add_collection3d(Poly3DCollection(faces, facecolors=shade(faces, col), edgecolors=(0, 0, 0, 0.15), linewidths=0.4))
ax.set_xlim(-50, 950); ax.set_ylim(-50, 950); ax.set_zlim(0, 1000)
ax.view_init(elev=22, azim=-58)
ax.set_box_aspect((1, 1, 1))
ax.set_axis_off()
fig.subplots_adjust(0, 0, 1, 1)
out = sys.argv[1] if len(sys.argv) > 1 else "examples/armchair_photo.png"
fig.savefig(out, facecolor="white")
print("wrote", out)
