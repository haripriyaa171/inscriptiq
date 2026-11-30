"""Full recognition pipeline:  photo -> RF-DETR finds every letter -> lines + spaces -> CNN names each letter -> text.

    python letter_pipeline.py wall.jpg                      # prints text, saves wall_result.jpg
    python letter_pipeline.py wall.jpg --thr 0.4 --tile 960 --conf 0.6 --keep letter

Library use (same result structure as pipeline.recognize_paragraph, so pages / reconstruct / report work unchanged):
    res = recognize_with_detector(img, predictor, detector, label_map)
Any object with .detect(img) -> [{"box": (x, y, w, h), "score": float}] works as `detector` (used by the tests).
"""
import os, sys, argparse
import cv2
import numpy as np
from config import *
from preprocess import to_gray


def get_detector(**kw):
    import rfdetr_detector
    return rfdetr_detector.get_detector(**kw)


# ----------------------------------------------------------------------------- layout
def nms_boxes(dets, iou=0.5):
    if len(dets) < 2: return dets
    keep = cv2.dnn.NMSBoxes([list(map(int, d["box"])) for d in dets], [float(d.get("score", 1)) for d in dets], 0.0, iou)
    return [dets[int(i)] for i in np.array(keep).reshape(-1)]


def filter_boxes(dets, img_shape, min_side=6, max_frac=0.5):
    """Drop slivers and boxes that cover a big part of the image (usually a whole-block false positive)."""
    H, W = img_shape[:2]
    return [d for d in dets if d["box"][2] >= min_side and d["box"][3] >= min_side
            and d["box"][2] * d["box"][3] <= max_frac * W * H]


def group_lines(dets, line_tol=0.6):
    """Cluster boxes into text lines by vertical centre. Works for slightly tilted lines (running mean)."""
    if not dets: return []
    med_h = float(np.median([d["box"][3] for d in dets]))
    lines = []
    for d in sorted(dets, key=lambda d: d["box"][1] + d["box"][3] / 2):
        cy = d["box"][1] + d["box"][3] / 2
        if lines and abs(cy - lines[-1]["cy"]) <= line_tol * med_h:
            L = lines[-1]; L["items"].append(d); L["cy"] = float(np.mean([i["box"][1] + i["box"][3] / 2 for i in L["items"]]))
        else:
            lines.append({"cy": cy, "items": [d]})
    for L in lines: L["items"].sort(key=lambda d: d["box"][0])
    return [L["items"] for L in sorted(lines, key=lambda L: L["cy"])]


def mark_spaces(line, space_factor=0.9):
    """-> list of bool (space before letter i). A gap wider than space_factor x median letter width = word space."""
    if not line: return []
    mw = float(np.median([d["box"][2] for d in line]))
    out, right = [False], line[0]["box"][0] + line[0]["box"][2]
    for d in line[1:]:
        out.append(d["box"][0] - right > space_factor * mw)
        right = max(right, d["box"][0] + d["box"][2])
    return out


def crop_letter(gray, box, pad=0.08):
    x, y, w, h = box; H, W = gray.shape
    px, py = int(w * pad) + 1, int(h * pad) + 1
    return gray[max(y - py, 0):min(y + h + py, H), max(x - px, 0):min(x + w + px, W)]


# ----------------------------------------------------------------------------- main
def recognize_with_detector(img, predictor, detector, label_map=None, conf_threshold=CONF_THRESHOLD,
                            det_threshold=0.35, tile=0, line_tol=0.6, space_factor=0.9, pad=0.08, keep_classes=None):
    if label_map is None:
        import modern_tamil; label_map = modern_tamil.effective_map()
    if hasattr(detector, "model"):                                     # real RF-DETR wrapper
        dets = detector.detect(img, threshold=det_threshold, tile=tile, keep_classes=keep_classes)
    else:
        dets = detector.detect(img)
    dets = filter_boxes(nms_boxes(dets), img.shape)
    gray = to_gray(img)
    vis = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    mask = np.zeros(gray.shape, np.uint8)
    result_lines, all_conf = [], []
    for li, line in enumerate(group_lines(dets, line_tol), 1):
        preds = predictor.predict([crop_letter(gray, d["box"], pad) for d in line])
        spaces = mark_spaces(line, space_factor)
        items, text = [], ""
        for d, sp, (cls, conf, top3) in zip(line, spaces, preds):
            unc = conf < conf_threshold
            tam = label_map.get(cls) or cls
            items.append({"class": cls, "tamil": tam, "conf": conf, "uncertain": unc, "top3": top3, "box": d["box"],
                          "space_before": sp, "det_conf": d.get("score", 1.0)})
            text += (" " if sp else "") + (f"[{tam}?]" if unc else tam)
            all_conf.append(conf)
            x, y, w, h = d["box"]
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 220) if unc else (0, 160, 0), 2)
            cv2.putText(vis, str(li), (x, max(y - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 80, 0), 1)
            mask[y:y + h, x:x + w] = 255
        result_lines.append({"items": items, "text": text, "avg_conf": float(np.mean([i["conf"] for i in items]))})
    return {"lines": result_lines, "text": "\n".join(l["text"] for l in result_lines),
            "avg_conf": float(np.mean(all_conf)) if all_conf else 0.0,
            "n_uncertain": sum(i["uncertain"] for l in result_lines for i in l["items"]),
            "n_detected": len(dets), "vis": vis, "bw": mask}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image"); ap.add_argument("--thr", type=float, default=0.35, help="detector confidence")
    ap.add_argument("--conf", type=float, default=CONF_THRESHOLD, help="classifier confidence below which a letter is [x?]")
    ap.add_argument("--tile", type=int, default=0, help="tile size for big photos, e.g. 960 (0 = whole image)")
    ap.add_argument("--keep", nargs="*", default=None, help="detector class names to keep (default: all)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import classifier, modern_tamil
    pred = classifier.load_predictor()
    if pred is None: sys.exit("No trained classifier in outputs/. Run:  python train.py")
    img = cv2.imdecode(np.fromfile(a.image, np.uint8), cv2.IMREAD_COLOR)
    if img is None: sys.exit(f"Cannot read image: {a.image}")
    det = get_detector()
    print(f"detector: RF-DETR {det.size}  classes={det.class_names}  info={ {k: det.info[k] for k in ('num_classes', 'resolution')} }")
    res = recognize_with_detector(img, pred, det, modern_tamil.effective_map(), a.conf, a.thr, a.tile, keep_classes=a.keep)
    print(f"letters detected: {res['n_detected']} | lines: {len(res['lines'])} | avg conf {res['avg_conf']:.2f} | uncertain {res['n_uncertain']}\n")
    print(res["text"])
    out = a.out or os.path.splitext(a.image)[0] + "_result.jpg"
    cv2.imencode(".jpg", res["vis"])[1].tofile(out); print(f"\nannotated image -> {out}")


if __name__ == "__main__":
    main()
