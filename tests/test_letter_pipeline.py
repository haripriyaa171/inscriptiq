"""Tests the detector->classifier pipeline logic WITHOUT torch/rfdetr (a fake detector returns the true boxes).
Run:  python tests/test_letter_pipeline.py"""
import os, sys, tempfile, random
import cv2, numpy as np
tmp = tempfile.mkdtemp()
os.environ.update(KAVETTU_DATASET=os.path.join(tmp, "ds"), KAVETTU_OUT=os.path.join(tmp, "out"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
random.seed(1); np.random.seed(1)
import dataset_io as dio, train, classifier, letter_pipeline as lp
root = os.environ["KAVETTU_DATASET"]; names = list("ABCDEF")
def glyph(c, jitter=3):
    im = np.random.randint(150, 200, (64, 64, 3), np.uint8)
    cv2.putText(im, c, (12 + random.randint(-jitter, jitter), 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (30, 30, 30), 3); return im
for split, n in (("train", 14), ("test", 4)):
    for c in names:
        d = os.path.join(root, split, f"class_{names.index(c):03d}"); os.makedirs(d)
        for i in range(n): cv2.imwrite(os.path.join(d, f"{i}.png"), glyph(c))
train.main("sklearn", algo="svm", log=lambda *a: None)
pred = classifier.load_predictor()
# page with 2 lines: "ABC DEF" and "FED"
canvas = np.full((300, 600, 3), 175, np.uint8); boxes, truth = [], ["ABC DEF", "FED"]
def put(line, y, gaps):
    x = 20
    for ch, gap in zip(line, gaps):
        x += gap; canvas[y:y + 64, x:x + 64] = glyph(ch); boxes.append({"box": (x, y + random.randint(-2, 2), 64, 64), "score": 0.9}); x += 64
put("ABCDEF", 40, [0, 6, 6, 90, 6, 6]); put("FED", 170, [0, 6, 6])
class Fake:
    def detect(self, img): return random.sample(boxes, len(boxes)) + [dict(boxes[0])]      # shuffled + one duplicate
lm = {f"class_{i:03d}": c for i, c in enumerate(names)}
res = lp.recognize_with_detector(canvas, pred, Fake(), lm, conf_threshold=0.0)
print(res["text"].replace("\n", " | "), "| detected", res["n_detected"])
assert res["n_detected"] == 9, "duplicate box must be removed by NMS"
assert res["text"].split("\n") == truth, res["text"]
assert res["vis"].shape == canvas.shape and res["bw"].shape == canvas.shape[:2]
print("letter pipeline OK")
