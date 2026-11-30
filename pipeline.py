"""Paragraph image -> recognized text (+confidence, uncertainty, Modern Tamil mapping)."""
import os, json
import cv2
from config import *
from segmentation import segment_paragraph, draw_boxes


def load_label_map():
    import modern_tamil
    return modern_tamil.effective_map()


def recognize_paragraph(img, predictor, label_map=None, conf_threshold=CONF_THRESHOLD, exclude=None, seg=None):
    """exclude: set of (line_idx, char_idx) crops the user removed in the Character Segmentation step."""
    label_map = label_map if label_map is not None else load_label_map()
    seg = seg if seg is not None else segment_paragraph(img)
    result_lines, all_conf = [], []
    exclude = exclude or set()
    for li, line in enumerate(seg["lines"]):
        line = {**line, "chars": [c for ci, c in enumerate(line["chars"]) if (li, ci) not in exclude]}
        if not line["chars"]: continue
        key = "gray" if getattr(predictor, "input_kind", "binary") == "gray" else "crop"
        preds = predictor.predict([c[key] for c in line["chars"]])
        items = []
        for c, (cls, conf, top3) in zip(line["chars"], preds):
            items.append({"class": cls, "tamil": (label_map.get(cls) or cls), "conf": conf,
                          "uncertain": conf < conf_threshold, "top3": top3,
                          "box": c["box"], "space_before": c["space_before"]})
            all_conf.append(conf)
        text = ""
        for it in items:
            text += (" " if it["space_before"] else "") + (it["tamil"] if not it["uncertain"] else f"[{it['tamil']}?]")
        result_lines.append({"items": items, "text": text,
                             "avg_conf": sum(i["conf"] for i in items) / max(len(items), 1)})
    return {"lines": result_lines, "text": "\n".join(l["text"] for l in result_lines),
            "avg_conf": sum(all_conf) / max(len(all_conf), 1),
            "n_uncertain": sum(i["uncertain"] for l in result_lines for i in l["items"]),
            "vis": draw_boxes(img, seg), "bw": seg["bw"]}
