"""Run:  python test_detector.py some_photo.jpg     -> tells exactly why the letter detector works or fails."""
import sys, os, traceback
import cv2
from config import RFDETR_PATH
print("weights file :", RFDETR_PATH, "-> exists" if os.path.exists(RFDETR_PATH) else "-> NOT FOUND")
try:
    import torch, rfdetr
    print("torch        :", torch.__version__, "| rfdetr:", getattr(rfdetr, "__version__", "installed"))
    import rfdetr_detector
    print("checkpoint   :", {k: v for k, v in rfdetr_detector.inspect_checkpoint(RFDETR_PATH).items() if k != "keys"})
    det = rfdetr_detector.get_detector(); print("loaded as    : RF-DETR", det.size)
    if len(sys.argv) > 1:
        img = cv2.imread(sys.argv[1]); d = det.detect(img, threshold=0.3, tile=960 if max(img.shape[:2]) > 1200 else 0)
        print("letters found:", len(d))
        for x, y, w, h in (b["box"] for b in d): cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.imwrite("detector_test.jpg", img); print("saved detector_test.jpg")
except Exception:
    print("\nFAILED - copy everything below and send it:\n"); traceback.print_exc()
