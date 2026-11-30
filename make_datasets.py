"""Build the two datasets your glyph-only data cannot give you directly.
  python make_datasets.py --lines 2000 --scenes 600 --out datasets
1) LINES  (module 6, CRNN)    datasets/lines/{train,val}/images + labels.csv + charset.json
2) SCENES (module 3, YOLO/RT-DETR)  datasets/detection/{images,labels}/{train,val} + data.yaml
   classes: 0 = inscription (text block), 1 = line
Glyph source: train-split glyphs -> train sets, val-split glyphs -> val sets (no glyph shared).
HONEST NOTE: these are SYNTHETIC (real glyph photos tiled on fake stone). Good for bootstrapping and for
checking your pipeline; a detector/CRNN trained only on them will NOT match real wall photos. Fine-tune on
real annotated images (see datasets/README.md for the labelling format)."""
import os, csv, json, random, argparse
import cv2
import numpy as np
from config import *
import dataset_io as dio
import tile_lines as tl


def stone_bg(h, w):
    r = random.randint(120, 215)                                           # warm sandstone / laterite tones (BGR)
    base = np.array([r * random.uniform(0.55, 0.8) * random.uniform(0.8, 0.95), r * random.uniform(0.75, 0.93), r], np.float32)
    if random.random() < 0.3: base[:] = base.mean()                       # grey granite
    bg = np.ones((h, w, 3), np.float32) * base
    for sc, amp in ((4, 14), (16, 10), (64, 14)):                         # multi-scale texture
        n = np.random.normal(0, 1, (h // sc + 2, w // sc + 2)).astype(np.float32)
        bg += (cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) * amp)[..., None]
    gx = np.linspace(-1, 1, w)[None, :, None] * random.uniform(-25, 25)   # uneven light
    gy = np.linspace(-1, 1, h)[:, None, None] * random.uniform(-25, 25)
    bg += gx + gy + np.random.normal(0, 4, (h, w, 1))
    return np.clip(bg, 0, 255)


def feather(h, w, r=6):
    m = np.zeros((h, w), np.float32); m[r:-r, r:-r] = 1
    return cv2.GaussianBlur(m, (0, 0), r / 2)


def make_scene(bank, size=640, negative_p=0.08):
    img = stone_bg(size, size); boxes = []
    if random.random() < negative_p:
        return img.astype(np.uint8), boxes                                    # negative image: no inscription
    n_lines = random.randint(1, 6); scale = random.uniform(0.9, 2.2)
    rows, widths = [], []
    for _ in range(n_lines):
        seq = [random.choice(sorted(bank)) for _ in range(random.randint(3, 9))]
        ln = tl.render_tile_line(bank, seq, width=None)
        ln = cv2.resize(ln, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        rows.append(ln); widths.append(ln.shape[1])
    W = max(widths); gap = int(random.randint(4, 16) * scale)
    ys, y = [], 0
    for r in rows: ys.append((y, y + r.shape[0])); y += r.shape[0] + gap
    H = y - gap
    if W + 40 >= size or H + 40 >= size:
        f = min((size - 40) / W, (size - 40) / H); rows = [cv2.resize(r, None, fx=f, fy=f) for r in rows]
        widths = [r.shape[1] for r in rows]; W = max(widths); gap = int(gap * f)
        ys, y = [], 0
        for r in rows: ys.append((y, y + r.shape[0])); y += r.shape[0] + gap
        H = y - gap
    block = np.zeros((size, size), np.float32); alpha = np.zeros((size, size), np.float32)
    ox, oy = random.randint(10, size - W - 10), random.randint(10, size - H - 10)
    line_boxes = []
    for r, (a, b), w_ in zip(rows, ys, widths):
        block[oy + a:oy + b, ox:ox + w_] = r; alpha[oy + a:oy + b, ox:ox + w_] = feather(r.shape[0], w_)
        line_boxes.append((ox, oy + a, ox + w_, oy + b))
    block_box = (ox, oy, ox + W, oy + H)
    ang = random.uniform(-4, 4); M = cv2.getRotationMatrix2D((size / 2, size / 2), ang, 1)
    block = cv2.warpAffine(block, M, (size, size)); alpha = cv2.warpAffine(alpha, M, (size, size))
    def tbox(bx):
        pts = np.array([[bx[0], bx[1], 1], [bx[2], bx[1], 1], [bx[2], bx[3], 1], [bx[0], bx[3], 1]], np.float32) @ M.T
        return (max(pts[:, 0].min(), 0), max(pts[:, 1].min(), 0), min(pts[:, 0].max(), size), min(pts[:, 1].max(), size))
    # carved look: darken/lighten stone by the tile luminance instead of pasting hard rectangles
    lum = (block - cv2.GaussianBlur(block, (0, 0), 12)) * random.uniform(0.6, 1.0)
    a3 = alpha[..., None] * 0.7
    img = img * (1 - a3) + (0.5 * block[..., None] + 0.5 * img) * a3 + lum[..., None] * alpha[..., None]
    if random.random() < 0.5: img = cv2.GaussianBlur(img, (3, 3), 0)
    img = img * random.uniform(0.85, 1.1) + np.random.normal(0, random.uniform(1, 5), img.shape)
    boxes.append((0, tbox(block_box)))
    boxes += [(1, tbox(b)) for b in line_boxes]
    return np.clip(img, 0, 255).astype(np.uint8), boxes


def yolo_line(cls, b, size):
    x0, y0, x1, y1 = b
    return f"{cls} {(x0 + x1) / 2 / size:.6f} {(y0 + y1) / 2 / size:.6f} {(x1 - x0) / size:.6f} {(y1 - y0) / size:.6f}"


def build(n_lines, n_scenes, out, val_frac=0.2, seed=0, root=None):
    random.seed(seed); np.random.seed(seed)
    D = dio.load_all(root); classes = D["classes"]
    tr_bank = tl.bank(*D["train"], classes); va_bank = {k: v for k, v in tl.bank(*D["val"], classes).items()} or tr_bank
    stats = {}
    for split, bank_, nl, ns in (("train", tr_bank, n_lines, n_scenes), ("val", va_bank, max(int(n_lines * val_frac), 1), max(int(n_scenes * val_frac), 1))):
        ldir = os.path.join(out, "lines", split, "images"); os.makedirs(ldir, exist_ok=True)
        with open(os.path.join(out, "lines", split, "labels.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f); w.writerow(["image", "labels"])
            names = sorted(bank_)
            for i in range(nl):
                seq = [random.choice(names) for _ in range(random.randint(3, tl.MAX_CHARS - 1))]
                cv2.imwrite(os.path.join(ldir, f"line_{i:05d}.png"), tl.render_tile_line(bank_, seq)); w.writerow([f"line_{i:05d}.png", " ".join(seq)])
        idir = os.path.join(out, "detection", "images", split); ydir = os.path.join(out, "detection", "labels", split)
        os.makedirs(idir, exist_ok=True); os.makedirs(ydir, exist_ok=True)
        for i in range(ns):
            img, boxes = make_scene(bank_)
            cv2.imwrite(os.path.join(idir, f"scene_{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            open(os.path.join(ydir, f"scene_{i:05d}.txt"), "w").write("\n".join(yolo_line(c, b, img.shape[0]) for c, b in boxes))
        stats[split] = {"lines": nl, "scenes": ns}
    json.dump({"classes": classes, "blank": 0, "note": "CRNN label ids = index in classes + 1"}, open(os.path.join(out, "lines", "charset.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(out, "detection", "data.yaml"), "w").write(
        f"path: {os.path.abspath(os.path.join(out, 'detection'))}\ntrain: images/train\nval: images/val\nnames:\n  0: inscription\n  1: line\n")
    open(os.path.join(out, "README.md"), "w", encoding="utf-8").write(README)
    return stats


README = """# Generated datasets (SYNTHETIC)
lines/       CRNN training lines: images/*.png (48x576 gray) + labels.csv (space separated class names) + charset.json
detection/   YOLO format scenes (640x640): images/{train,val}, labels/{train,val}, data.yaml
             classes: 0 inscription (whole text block), 1 line.  Label line:  class cx cy w h  (normalised 0-1)

Train the detector (pip install ultralytics):
    yolo detect train data=detection/data.yaml model=yolov8n.pt imgsz=640 epochs=50
    (RT-DETR:  model=rtdetr-l.pt)   then copy runs/detect/train/weights/best.pt -> outputs/detector.pt

Limits: glyphs are tiled photos on generated stone, so models trained ONLY on this will not transfer to real
wall photos. Use it to bootstrap, then add REAL annotated images in the same format (label with LabelImg /
Label Studio / Roboflow, export YOLO) and fine-tune. Real lines for CRNN: add rows to labels.csv with verified
class sequences (real_lines_template.csv shows the format).
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", type=int, default=2000); ap.add_argument("--scenes", type=int, default=600)
    ap.add_argument("--out", default="datasets"); ap.add_argument("--dataset", default=None); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(build(a.lines, a.scenes, a.out, root=a.dataset, seed=a.seed))
