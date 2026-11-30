"""RF-DETR letter detector wrapper  (your weights: outputs/letter_detector_rfdetr.pth).

    pip install torch rfdetr supervision

Usage
    from rfdetr_detector import get_detector
    det = get_detector()                         # loads once
    boxes = det.detect(bgr_image, threshold=0.35)  # [{"box": (x, y, w, h), "score": .., "cls_id": .., "cls_name": ..}]

The checkpoint is inspected first (num_classes, resolution, encoder) and the matching RF-DETR size
(nano / small / base / medium / large) is chosen automatically. Override with env KAVETTU_RFDETR_SIZE=base.
Large wall photos: use tile=960 (overlapping tiles + NMS) so small letters are not lost when the image is
shrunk to the model resolution.
"""
import os
import cv2
import numpy as np
from config import RFDETR_PATH

_SIZES = {"nano": "RFDETRNano", "small": "RFDETRSmall", "base": "RFDETRBase", "medium": "RFDETRMedium", "large": "RFDETRLarge"}
_RES_TO_SIZE = {384: "nano", 512: "small", 560: "base", 576: "medium"}


def inspect_checkpoint(path):
    """-> dict(num_classes, resolution, encoder, class_names, guess).  Needs torch only."""
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck.get("args", {}) if isinstance(ck, dict) else {}
    a = a if isinstance(a, dict) else vars(a)
    names = a.get("class_names") or ck.get("class_names") if isinstance(ck, dict) else None
    enc = str(a.get("encoder", ""))
    res = a.get("resolution")
    guess = "large" if "base" in enc else _RES_TO_SIZE.get(int(res), "base") if res else "base"
    if isinstance(ck, dict) and ck.get("kalvettu_variant") in _SIZES: guess = ck["kalvettu_variant"]      # saved by your training script
    sd = ck.get("model", ck) if isinstance(ck, dict) else {}
    head = next((v for k, v in sd.items() if k.endswith("class_embed.bias")), None)
    n_cls = a.get("num_classes") or (len(names) if names else None) or (int(head.shape[0]) - 1 if head is not None else None)   # head = classes + 1
    return {"num_classes": n_cls, "head_outputs": int(head.shape[0]) if head is not None else None,
            "resolution": res, "encoder": enc, "class_names": names, "guess": guess, "keys": list(a)[:40]}


def _nms(dets, iou=0.5):
    if len(dets) < 2: return dets
    keep = cv2.dnn.NMSBoxes([list(map(int, d["box"])) for d in dets], [float(d["score"]) for d in dets], 0.0, iou)
    return [dets[int(i)] for i in np.array(keep).reshape(-1)]


class RFDETRDetector:
    def __init__(self, path=RFDETR_PATH, size=None, device=None):
        if not os.path.exists(path):
            raise FileNotFoundError(f"RF-DETR weights not found: {path}  (copy letter_detector_rfdetr.pth into outputs/)")
        import rfdetr
        self.path, self.info = path, inspect_checkpoint(path)
        size = (size or os.environ.get("KAVETTU_RFDETR_SIZE") or self.info["guess"]).lower()
        order = [size] + [s for s in _SIZES if s != size]            # try the guess first, then the others
        err = {}
        for s in order:
            cls = getattr(rfdetr, _SIZES[s], None)
            if cls is None: continue
            kw = {"pretrain_weights": path}
            if self.info["num_classes"]: kw["num_classes"] = int(self.info["num_classes"])
            if self.info["resolution"]: kw["resolution"] = int(self.info["resolution"])
            if device: kw["device"] = device
            try:
                self.model = cls(**kw); self.size = s; break
            except Exception as e:                                    # wrong size -> shape mismatch -> try the next
                err[s] = str(e)[:120]
        else:
            raise RuntimeError(f"Could not load {path} with any RF-DETR size: {err}")
        self.class_names = self.info["class_names"]

    def _raw(self, rgb, threshold):
        from PIL import Image
        d = self.model.predict(Image.fromarray(rgb), threshold=threshold)
        out = []
        for (x0, y0, x1, y1), s, c in zip(d.xyxy, d.confidence, d.class_id):
            cid = int(c)
            name = (self.class_names[cid] if self.class_names and 0 <= cid < len(self.class_names) else str(cid))
            out.append({"box": (int(x0), int(y0), int(x1 - x0), int(y1 - y0)), "score": round(float(s), 3), "cls_id": cid, "cls_name": name})
        return out

    def detect(self, img, threshold=0.35, tile=0, overlap=0.2, nms_iou=0.5, keep_classes=None):
        """img = BGR/gray numpy (OpenCV style).  tile>0 -> sliding window of that size."""
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        up = 1.0
        if max(H, W) < 1100:                      # small photo: enlarge it so the letters are big enough for the detector
            up = 1280.0 / max(H, W); rgb = cv2.resize(rgb, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC); H, W = rgb.shape[:2]
        if not tile or max(H, W) <= tile * 1.2:
            dets = self._raw(rgb, threshold)
        else:
            dets, step = [], max(int(tile * (1 - overlap)), 1)
            for y in sorted({*range(0, max(H - tile, 0) + 1, step), max(H - tile, 0)}):
                for x in sorted({*range(0, max(W - tile, 0) + 1, step), max(W - tile, 0)}):
                    for d in self._raw(np.ascontiguousarray(rgb[y:y + tile, x:x + tile]), threshold):
                        bx, by, bw, bh = d["box"]; d["box"] = (bx + x, by + y, bw, bh); dets.append(d)
            dets = _nms(dets, nms_iou)
        if up != 1.0:
            for d in dets: d["box"] = tuple(int(round(v / up)) for v in d["box"])
        if keep_classes:
            dets = [d for d in dets if d["cls_name"] in keep_classes or d["cls_id"] in keep_classes]
        return sorted(dets, key=lambda d: (d["box"][1], d["box"][0]))


_CACHE = {}


def get_detector(path=RFDETR_PATH, size=None):
    k = (path, size)
    if k not in _CACHE: _CACHE[k] = RFDETRDetector(path, size)
    return _CACHE[k]


if __name__ == "__main__":
    import sys, json
    print(json.dumps(inspect_checkpoint(sys.argv[1] if len(sys.argv) > 1 else RFDETR_PATH), ensure_ascii=False, indent=1, default=str))
