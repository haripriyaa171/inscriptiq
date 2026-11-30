"""ONE shared preprocessing used for training, synthetic data and inference.
Mismatch between these is the #1 reason paragraph recognition fails."""
import cv2
import numpy as np
from config import IMG_SIZE


def to_gray(img):
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def binarize(gray):
    """Returns INK = 255 (white strokes) on BLACK = 0 background.
    Works for dark-on-light and light-on-dark input (auto polarity)."""
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    # flatten uneven lighting / stone texture before thresholding
    bg = cv2.GaussianBlur(gray, (0, 0), max(gray.shape) / 12 if max(gray.shape) > 200 else 25)
    gray = cv2.normalize(cv2.divide(gray.astype(np.float32), bg.astype(np.float32) + 1, scale=128),
                         None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Otsu INV assumes dark ink. If most pixels are ink, polarity is reversed.
    if bw.mean() > 127:
        bw = cv2.bitwise_not(bw)
    return bw


def tight_crop(bw, margin=0):
    ys, xs = np.where(bw > 0)
    if len(xs) == 0:
        return bw
    y0, y1 = max(ys.min() - margin, 0), ys.max() + 1 + margin
    x0, x1 = max(xs.min() - margin, 0), xs.max() + 1 + margin
    return bw[y0:y1, x0:x1]


def normalize_glyph(bw, size=IMG_SIZE, pad_ratio=0.12):
    """Ink-on-black binary glyph -> centered square float32 [0,1] image.
    Aspect ratio is PRESERVED (no stretching)."""
    g = tight_crop(bw)
    h, w = g.shape[:2]
    side = max(h, w)
    pad = int(side * pad_ratio)
    canvas = np.zeros((side + 2 * pad, side + 2 * pad), np.uint8)
    y = (canvas.shape[0] - h) // 2
    x = (canvas.shape[1] - w) // 2
    canvas[y:y + h, x:x + w] = g
    canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    return canvas.astype(np.float32) / 255.0


def imread_unicode(path, flags=cv2.IMREAD_UNCHANGED):
    """cv2.imread fails on Windows for Tamil/Unicode paths. This works everywhere."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, flags)
    except Exception:
        return None


def load_glyph_file(path):
    img = imread_unicode(path)
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 4:      # transparent PNG
        alpha = img[:, :, 3]
        rgb = img[:, :, :3].copy()
        rgb[alpha == 0] = 255
        img = rgb
    return binarize(to_gray(img))
