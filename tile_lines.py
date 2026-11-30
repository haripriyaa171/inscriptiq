"""Synthetic LINE images for sequence OCR (CRNN+CTC), built from your REAL gray glyph photos.
Each line = real glyph tiles side by side + jitter. Ground truth = exact class sequence.
Honest note: real inscription lines look different from tiled lines; treat CRNN trained on this as a
starting point, then fine-tune on real annotated lines."""
import os, csv, random
import cv2
import numpy as np
from config import *

LINE_H = 48
MAX_CHARS = 12
LINE_W = LINE_H * MAX_CHARS      # fixed canvas for batch training; inference accepts any width


def render_tile_line(tiles_by_class, seq, h=LINE_H, width=LINE_W):
    parts, fills = [], []
    for c in seq:
        t = random.choice(tiles_by_class[c])
        s = random.uniform(0.8, 1.0)
        th = max(int(h * s), 8)
        t = cv2.resize(t, (th, th), interpolation=cv2.INTER_AREA)
        t = np.clip(t.astype(np.float32) * random.uniform(0.85, 1.15) + random.uniform(-12, 12), 0, 255).astype(np.uint8)
        pad = h - th
        top = random.randint(0, pad)
        parts.append(np.pad(t, ((top, pad - top), (0, random.randint(0, 5))), mode="edge"))
        fills.append(int(np.median(t)))
    line = np.hstack(parts)
    fill = int(np.mean(fills))
    if width is None:
        return line
    if line.shape[1] < width:
        line = np.pad(line, ((0, 0), (0, width - line.shape[1])), constant_values=fill)
    return line[:, :width]


def bank(X, y, classes):
    d = {}
    for img, c in zip(X, y):
        d.setdefault(classes[c], []).append(img)
    return d


def sample_batch(tiles_by_class, n, min_len=3, max_len=MAX_CHARS - 1):
    names = sorted(tiles_by_class)
    imgs, labs = [], []
    for _ in range(n):
        seq = [random.choice(names) for _ in range(random.randint(min_len, max_len))]
        imgs.append(render_tile_line(tiles_by_class, seq)); labs.append(seq)
    return np.array(imgs, np.uint8), labs


def export(tiles_by_class, n=200, out=TILE_DIR):
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    imgs, labs = sample_batch(tiles_by_class, n)
    with open(os.path.join(out, "annotations.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["image", "labels"])
        for i, (im, l) in enumerate(zip(imgs, labs)):
            name = f"line_{i:05d}.png"; cv2.imwrite(os.path.join(out, "images", name), im); w.writerow([name, " ".join(l)])
    return out
