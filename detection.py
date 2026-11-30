"""Module 3 - Inscription / text-region detection.
 * 'classical' : morphology + contours (works with no training data, OpenCV only)
 * 'yolo'      : your trained RT-DETR / YOLO weights at outputs/detector.pt  (pip install ultralytics)
Trained weights need YOUR annotated inscription images; none exist in this project yet."""
import os
import cv2
import numpy as np
from config import DETECTOR_PATH, RFDETR_PATH


def detector_available():
    try:
        import ultralytics  # noqa
        return os.path.exists(DETECTOR_PATH)
    except ImportError:
        return False


def detect_classical(img, min_area_frac=0.002, merge=True):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    grad = cv2.morphologyEx(cv2.GaussianBlur(g, (3, 3), 0), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h, w = g.shape
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 25), max(5, h // 60)))
    closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k) if merge else bw
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        x, y, bw_, bh = cv2.boundingRect(c)
        if bw_ * bh < min_area_frac * w * h: continue
        density = float((bw[y:y + bh, x:x + bw_] > 0).mean())      # texture-edge density as a crude score
        out.append({"box": (x, y, bw_, bh), "score": round(density, 3)})
    return sorted(out, key=lambda d: (d["box"][1], d["box"][0]))


def detect_yolo(img, conf=0.25):
    from ultralytics import YOLO
    r = YOLO(DETECTOR_PATH)(img, conf=conf, verbose=False)[0]
    return [{"box": (int(b[0]), int(b[1]), int(b[2] - b[0]), int(b[3] - b[1])), "score": round(float(s), 3)}
            for b, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]


def rfdetr_available():
    """Your RF-DETR letter detector: outputs/letter_detector_rfdetr.pth + pip install rfdetr (needs torch)."""
    try:
        import importlib.util
        return os.path.exists(RFDETR_PATH) and importlib.util.find_spec("rfdetr") is not None
    except Exception:
        return False


def detect_rfdetr(img, conf=0.35, tile=0):
    import rfdetr_detector
    return rfdetr_detector.get_detector().detect(img, threshold=conf, tile=tile)


def detect(img, method="classical", **kw):
    if method == "rfdetr":
        return detect_rfdetr(img, **{k: v for k, v in kw.items() if k in ("conf", "tile")})
    return detect_yolo(img, **{k: v for k, v in kw.items() if k == "conf"}) if method == "yolo" else detect_classical(img, **{k: v for k, v in kw.items() if k != "conf"})


def draw(img, regions):
    vis = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for i, r in enumerate(regions, 1):
        x, y, w, h = r["box"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 140, 255), 3)
        cv2.putText(vis, str(i), (x + 4, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 220), 2)
    return vis


def crop_regions(img, regions, pad=8):
    H, W = img.shape[:2]
    return [img[max(y - pad, 0):min(y + h + pad, H), max(x - pad, 0):min(x + w + pad, W)] for x, y, w, h in (r["box"] for r in regions)]
