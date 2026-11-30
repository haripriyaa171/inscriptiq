"""Paragraph image -> lines -> characters (reading order).
Handles Tamil-style marks (pulli, kombu) by merging small / overlapping boxes."""
import cv2
import numpy as np
from preprocess import to_gray, binarize
from dataset_io import letterbox_gray


def enhance(img):
    gray = to_gray(img)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def segment_lines(bw, min_height=8):
    """Horizontal projection profile -> list of (y0, y1)."""
    prof = (bw > 0).sum(axis=1).astype(np.float32)
    prof = np.convolve(prof, np.ones(3) / 3, mode="same")
    thr = max(prof.max() * 0.02, 1)
    lines, start = [], None
    for y, v in enumerate(prof):
        if v > thr and start is None:
            start = y
        elif v <= thr and start is not None:
            if y - start >= min_height:
                lines.append((start, y))
            start = None
    if start is not None and len(prof) - start >= min_height:
        lines.append((start, len(prof)))
    return lines


def _merge(boxes, gap_x=2):
    """Merge boxes that overlap horizontally (dots/marks belong to a letter)."""
    boxes = sorted(boxes, key=lambda b: b[0])
    merged = []
    for b in boxes:
        if merged:
            a = merged[-1]
            a_r, b_r = a[0] + a[2], b[0] + b[2]
            overlap = min(a_r, b_r) - max(a[0], b[0])
            if overlap > -gap_x:
                x0, y0 = min(a[0], b[0]), min(a[1], b[1])
                x1 = max(a_r, b_r)
                y1 = max(a[1] + a[3], b[1] + b[3])
                merged[-1] = (x0, y0, x1 - x0, y1 - y0)
                continue
        merged.append(b)
    return merged


def segment_chars(line_bw, min_area=25, ref_h=None, min_fill=0.12):
    n, _, stats, _ = cv2.connectedComponentsWithStats((line_bw > 0).astype(np.uint8), 8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in stats[i])
        if a < min_area:
            continue
        if a / float(w * h) < min_fill:            # sparse/thin noise blob
            continue
        if ref_h and h < 0.3 * ref_h and w < 0.3 * ref_h and a < 0.05 * ref_h ** 2:
            continue                                # tiny speck (real marks are kept by merge)
        boxes.append((x, y, w, h))
    if not boxes:
        return []
    med_h = np.median([b[3] for b in boxes])
    boxes = [b for b in boxes if b[3] > 0.15 * med_h or b[2] > 0.3 * med_h]
    return _merge(boxes)


def remove_noise(bw, rel=0.2):
    """Drop components much smaller than the typical character (stone specks)."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats((bw > 0).astype(np.uint8), 8)
    if n <= 1:
        return bw
    areas = stats[1:, 4]
    ref = np.percentile(areas, 90)          # size of real characters, not speckles
    keep = np.zeros(n, bool)
    keep[1:] = areas >= max(rel * ref, 15)
    return (keep[lab] * 255).astype(np.uint8)


def _segment_classic(img):
    """Returns dict(bw, lines=[{'y0','y1','chars':[{'box','crop'}]}], gaps)."""
    raw = to_gray(img)
    gray = enhance(img)
    bw = binarize(gray)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)
    bw = remove_noise(bw)
    out = {"bw": bw, "enhanced": gray, "lines": []}
    lines_yy = segment_lines(bw)
    if lines_yy:
        med = np.median([b - a for a, b in lines_yy])
        lines_yy = [(a, b) for a, b in lines_yy if (b - a) >= 0.4 * med]
    n, _, st, _ = cv2.connectedComponentsWithStats((bw > 0).astype(np.uint8), 8)
    hs = st[1:, 3][st[1:, 4] >= max(25, np.percentile(st[1:, 4], 60))] if n > 1 else []
    ref_h = float(np.median(hs)) if len(hs) else None
    for (y0, y1) in lines_yy:
        lb = bw[y0:y1]
        boxes = segment_chars(lb, ref_h=ref_h)
        if ref_h:   # drop boxes far shorter than a real character AND not near one (noise)
            boxes = [b for b in boxes if b[3] >= 0.4 * ref_h or b[2] >= 0.4 * ref_h]
        if not boxes:
            continue
        widths = [b[2] for b in boxes]
        med_w = float(np.median(widths))
        chars, prev_r = [], None
        for (x, y, w, h) in boxes:
            gap = (x - prev_r) if prev_r is not None else 0
            m = int(0.12 * max(w, h))                       # small margin like the dataset crops
            ya, yb = max(y0 + y - m, 0), min(y0 + y + h + m, raw.shape[0])
            xa, xb = max(x - m, 0), min(x + w + m, raw.shape[1])
            chars.append({"box": (x, y0 + y, w, h),
                          "crop": lb[y:y + h, x:x + w],           # binary (ink=white) - legacy route
                          "gray": letterbox_gray(raw[ya:yb, xa:xb]),   # photo crop - gray route
                          "space_before": bool(prev_r is not None and gap > 0.8 * med_w)})
            prev_r = x + w
        out["lines"].append({"y0": y0, "y1": y1, "chars": chars})
    return out


def draw_boxes(img, seg):
    vis = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for li, line in enumerate(seg["lines"]):
        for ci, c in enumerate(line["chars"]):
            x, y, w, h = c["box"]
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 200), 1)
    return vis


# ------------------------------------------------------------------ stone-texture fallback (column projection)
def ink_map(gray, ref):
    """Carved strokes are thin DARK lines on lighter stone: black-hat keeps them, ignores uneven lighting / grain."""
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(int(ref * 0.30) | 1, 9),) * 2)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k).astype(np.float32)
    bh = cv2.GaussianBlur(bh, (0, 0), max(ref * 0.02, 1.2))
    _, bw = cv2.threshold(np.clip(bh * 255 / max(bh.max(), 1), 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bw, 8)
    keep = np.zeros(n, bool); keep[1:] = st[1:, 4] >= max(ref * ref * 0.004, 12)
    return (keep[lab] * 255).astype(np.uint8)


def split_columns(band, h):
    """Cut one text line into letters: dynamic programming over the column ink profile
    (cuts prefer low-ink valleys and letter widths close to ~0.95 x line height)."""
    prof = band.sum(0).astype(float) / 255; W = len(prof)
    k = max(int(h * 0.06), 3); prof = np.convolve(prof, np.ones(k) / k, "same")
    p, wmin, wmax = 0.95 * h, max(int(0.45 * h), 4), int(1.6 * h)
    if W < wmin: return [(0, W)]
    INF = 1e18; best = np.full(W + 1, INF); prev = np.zeros(W + 1, int); best[0] = 0; pm = prof.max() + 1e-6
    for x in range(1, W + 1):
        for w in range(wmin, min(wmax, x) + 1):
            s = x - w
            if best[s] >= INF: continue
            c = best[s] + ((w - p) / p) ** 2 + 2.5 * prof[min(x, W - 1)] / pm * (x < W)
            if c < best[x]: best[x] = c; prev[x] = s
    end = W if best[W] < INF else int(np.argmin(best[max(W - wmin, 0):]) + max(W - wmin, 0))
    cuts = [end]
    while cuts[-1] > 0: cuts.append(int(prev[cuts[-1]]))
    cuts = cuts[::-1]
    return list(zip(cuts[:-1], cuts[1:]))


def _segment_columns(img):
    raw = to_gray(img); H, W = raw.shape
    ref = H * 0.6 if W / H >= 3.5 else max(20, H / 8)
    bw = ink_map(raw, ref); out = {"bw": bw, "enhanced": enhance(img), "lines": []}
    bands = segment_lines(bw, min_height=max(int(ref * 0.5), 8)) if W / H < 3.5 else [(0, H)]
    for (a, b) in bands:
        r = bw[a:b].sum(1).astype(float); r = np.convolve(r, np.ones(5) / 5, "same")
        ys = np.where(r > r.max() * 0.25)[0]
        if len(ys) < 5: continue
        h0 = int(ys[-1] - ys[0]); pad = int(0.12 * h0)           # padding keeps tall marks (pulli, kombu)
        y0, y1 = max(a + int(ys[0]) - pad, 0), min(a + int(ys[-1]) + pad + 1, H)
        h = y1 - y0
        if h < 12: continue
        chars, prev_r, widths = [], None, []
        for (x0, x1) in split_columns(bw[y0:y1], h):
            if bw[y0:y1, x0:x1].sum() / 255 < 0.02 * h * h: continue      # empty cell
            widths.append(x1 - x0)
        med_w = float(np.median(widths)) if widths else 1
        for (x0, x1) in split_columns(bw[y0:y1], h):
            if bw[y0:y1, x0:x1].sum() / 255 < 0.02 * h * h: continue
            gap = (x0 - prev_r) if prev_r is not None else 0
            chars.append({"box": (x0, y0, x1 - x0, h), "crop": bw[y0:y1, x0:x1], "gray": letterbox_gray(raw[y0:y1, x0:x1]),
                          "space_before": bool(prev_r is not None and gap > 0.6 * med_w)})
            prev_r = x1
        if chars: out["lines"].append({"y0": y0, "y1": y1, "chars": chars})
    return out


def segment_paragraph(img):
    """Classic projection/connected-component route; if it finds suspiciously few letters
    (typical on textured stone) the column-projection route is used instead."""
    H, W = img.shape[:2]
    if W / H >= 3.5:                       # a single line cropped tight: letters touch, classic boxes merge several letters
        try:
            alt = _segment_columns(img)
            if alt["lines"]: return alt
        except Exception: pass
    out = _segment_classic(img)
    n = sum(len(l["chars"]) for l in out["lines"])
    if n >= 6: return out
    try: alt = _segment_columns(img)
    except Exception: return out
    return alt if sum(len(l["chars"]) for l in alt["lines"]) > n else out
