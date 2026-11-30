"""Builds synthetic lines/paragraphs from YOUR character images.
Ground truth = exact class sequence (saved to CSV + JSON).
NOTE: random sequences are NOT real Tamil sentences. Original dataset is never modified."""
import os, json, csv, random, zipfile
import cv2
import numpy as np
from config import *
from preprocess import load_glyph_file, tight_crop


class GlyphBank:
    def __init__(self, root=DATASET_DIR):
        self.glyphs = {}
        for cls in sorted(os.listdir(root)):
            d = os.path.join(root, cls)
            if not os.path.isdir(d):
                continue
            items = []
            for f in os.listdir(d):
                if f.lower().endswith(IMG_EXTS):
                    g = load_glyph_file(os.path.join(d, f))
                    if g is not None and g.sum() > 0:
                        items.append(tight_crop(g))
            if items:
                self.glyphs[cls] = items
        self.classes = sorted(self.glyphs)

    def sample(self, cls):
        return random.choice(self.glyphs[cls])


def _stone_background(h, w, dark=False):
    base = random.randint(90, 130) if dark else random.randint(170, 225)
    bg = np.full((h, w), base, np.float32)
    n = np.random.normal(0, 1, (h // 4 + 1, w // 4 + 1)).astype(np.float32)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) * random.uniform(8, 18)
    bg += n + np.random.normal(0, random.uniform(3, 9), (h, w))
    return np.clip(bg, 0, 255)


def render_line(bank, seq, glyph_h=56, space_every=None, touch_prob=0.0, margin=16):
    """seq = list of class names. Returns (ink_mask uint8, boxes)."""
    parts, boxes, x = [], [], margin
    H = glyph_h + 2 * margin
    mask = np.zeros((H, 4000), np.uint8)
    for i, cls in enumerate(seq):
        g = bank.sample(cls)
        h0, w0 = g.shape
        scale = glyph_h / max(h0, 1)
        scale = min(scale, 1.4 * glyph_h / max(w0, 1))   # keep wide glyphs sane
        scale *= random.uniform(0.85, 1.05)
        nh, nw = max(int(h0 * scale), 4), max(int(w0 * scale), 4)
        g = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA)
        g = (g > 100).astype(np.uint8) * 255
        y = margin + (glyph_h - nh) // 2 + random.randint(-3, 3)     # baseline jitter
        y = int(np.clip(y, 0, H - nh))
        if x + nw + margin >= mask.shape[1]:
            break
        mask[y:y + nh, x:x + nw] = np.maximum(mask[y:y + nh, x:x + nw], g)
        boxes.append((x, y, nw, nh))
        gap = random.randint(-1, 1) if random.random() < touch_prob else random.randint(6, 16)
        if space_every and (i + 1) % space_every == 0:
            gap += random.randint(28, 45)
        x += nw + gap
    return mask[:, : x + margin], boxes


def mask_to_image(mask, dark_stone=False, blur=True, rotate=True, brightness=True):
    h, w = mask.shape
    bg = _stone_background(h, w, dark_stone)
    m = cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32) / 255.0
    ink = random.randint(10, 60) if not dark_stone else random.randint(200, 245)
    img = bg * (1 - m) + ink * m
    if blur and random.random() < 0.5:
        k = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if brightness:
        img = img * random.uniform(0.8, 1.15) + random.uniform(-15, 15)
    if rotate:
        a = random.uniform(-2.0, 2.0)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return np.clip(img, 0, 255).astype(np.uint8)


def render_paragraph(bank, n_lines=4, chars_per_line=(8, 16), **kw):
    lines, labels = [], []
    for _ in range(n_lines):
        seq = [random.choice(bank.classes) for _ in range(random.randint(*chars_per_line))]
        m, _ = render_line(bank, seq, **kw)
        lines.append(m); labels.append(seq)
    W = max(l.shape[1] for l in lines)
    gap = np.zeros((20, W), np.uint8)
    rows = []
    for l in lines:
        pad = np.zeros((l.shape[0], W - l.shape[1]), np.uint8)
        rows += [np.hstack([l, pad]), gap]
    return np.vstack(rows), labels


def generate(n=500, mode="line", out=SYNTH_DIR, root=DATASET_DIR, seed=None, **kw):
    if seed is not None:
        random.seed(seed); np.random.seed(seed)
    bank = GlyphBank(root)
    if not bank.classes:
        raise RuntimeError("No glyphs found in dataset.")
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    rows = []
    for i in range(n):
        dark = random.random() < 0.3
        if mode == "paragraph":
            mask, labels = render_paragraph(bank, **kw)
            flat = [c for l in labels for c in l]
        else:
            seq = [random.choice(bank.classes) for _ in range(random.randint(6, 18))]
            mask, _ = render_line(bank, seq, **kw)
            labels, flat = [seq], seq
        img = mask_to_image(mask, dark_stone=dark)
        name = f"{mode}_{i:06d}.png"
        cv2.imwrite(os.path.join(out, "images", name), img)
        rows.append({"image": name, "labels": " ".join(flat),
                     "lines": [" ".join(l) for l in labels], "random_sequence": True})
    with open(os.path.join(out, "annotations.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["image", "labels"])
        for r in rows: w.writerow([r["image"], r["labels"]])
    json.dump(rows, open(os.path.join(out, "annotations.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    return rows


def zip_export(out=SYNTH_DIR):
    zp = os.path.join(OUTPUT_DIR, "synthetic_dataset.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for r, _, fs in os.walk(out):
            for f in fs:
                p = os.path.join(r, f); z.write(p, os.path.relpath(p, out))
    return zp


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    generate(n)
    print(f"Generated {n} synthetic lines in {SYNTH_DIR}")
