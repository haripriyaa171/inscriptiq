"""Letter finding used by the Lines, Characters and Recognition steps (so all three always agree).
RF-DETR detector when it can run, otherwise the classic / column segmentation. Errors go to the terminal and outputs/detector_error.log."""
import os, traceback, time
import cv2, numpy as np
from config import *
from preprocess import to_gray, binarize
from segmentation import segment_paragraph, letterbox_gray, enhance
import letter_pipeline as LP


def detector_available():
    import importlib.util as iu
    return os.path.exists(RFDETR_PATH) and iu.find_spec("rfdetr") is not None and iu.find_spec("torch") is not None


def log_error(e):
    msg = "".join(traceback.format_exception(e))
    print("\n[InscriptIQ] Letter detector could not run:\n" + msg)
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        open(os.path.join(OUTPUT_DIR, "detector_error.log"), "a", encoding="utf-8").write(f"--- {time.ctime()}\n{msg}\n")
    except Exception: pass


def seg_from_detector(img, det_threshold=0.2):
    import rfdetr_detector
    det = rfdetr_detector.get_detector()
    tile = 960 if max(img.shape[:2]) > 1200 else 0
    dets = LP.filter_boxes(LP.nms_boxes(det.detect(img, threshold=det_threshold, tile=tile)), img.shape)
    gray = to_gray(img); bw = binarize(gray); lines = []
    for line in LP.group_lines(dets):
        spaces = LP.mark_spaces(line); chars = []
        for d, sp in zip(line, spaces):
            x, y, w, h = d["box"]; cr = LP.crop_letter(gray, d["box"])
            chars.append({"box": d["box"], "gray": letterbox_gray(cr), "crop": bw[max(y, 0):y + h, max(x, 0):x + w], "space_before": sp, "score": d.get("score", 1.0)})
        lines.append({"y0": min(d["box"][1] for d in line), "y1": max(d["box"][1] + d["box"][3] for d in line), "chars": chars})
    return {"bw": bw, "enhanced": enhance(img), "lines": lines}


def find_letters(img, det_threshold=0.2):
    """-> (seg, method) with method in {"detector", "basic"}."""
    if detector_available():
        try:
            seg = seg_from_detector(img, det_threshold)
            if sum(len(l["chars"]) for l in seg["lines"]) > 0: return seg, "detector"
        except Exception as e: log_error(e)
    return segment_paragraph(img), "basic"
