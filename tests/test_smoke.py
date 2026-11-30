"""No-TensorFlow, no-Streamlit smoke test of the whole data -> train -> recognise -> text pipeline.
Builds a tiny fake dataset (class-specific shapes on noisy 'stone'), so it validates the CODE, not Tamil accuracy.
Run:  python tests/test_smoke.py"""
import os, sys, tempfile, random
import cv2, numpy as np
tmp = tempfile.mkdtemp()
root = os.path.join(tmp, "ds")
os.environ.update(KAVETTU_DATASET=root, KAVETTU_OUT=os.path.join(tmp, "out"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

random.seed(0); np.random.seed(0)
for split, n in (("train", 12), ("test", 4)):
    for c in range(6):
        d = os.path.join(root, split, f"class_{c:03d}"); os.makedirs(d)
        for i in range(n):
            im = np.random.randint(150, 200, (64, 64, 3), np.uint8)
            cv2.putText(im, "ABCDEF"[c], (12 + random.randint(-4, 4), 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (30, 30, 30), 3)
            cv2.imwrite(os.path.join(d, f"{i:03d}.png"), im)

import dataset_io as dio, dataset_analyzer, train, classifier, evaluate_model, ml_lab
import enhancement, detection, reconstruct, modern_tamil, analysis, tile_lines, crnn
from pipeline import recognize_paragraph

r = dataset_analyzer.analyze(); assert r["summary"]["num_classes"] == 6, r
D = dio.load_all(); assert D["test"] is not None and len(D["test"][1]) == 24
train.main("sklearn", algo="svm", log=lambda *a: None)
p = classifier.load_predictor(); ev = evaluate_model.evaluate(p, *D["test"], D["classes"])
print("char accuracy on fake test:", round(ev["accuracy"], 3)); assert ev["accuracy"] > 0.5
print(ml_lab.compare(D)[0])
tl, labs = tile_lines.sample_batch(tile_lines.bank(*D["train"], D["classes"]), 2); assert tl.shape == (2, 48, 576)
img = cv2.cvtColor(np.hstack([np.pad(x, ((20, 20), (10, 10)), constant_values=int(np.median(x))) for x in D["test"][0][:5]]), cv2.COLOR_GRAY2BGR)
enh, _ = enhancement.enhance_pipeline(img, deskew=True); assert enh.shape == img.shape
assert isinstance(detection.detect(img), list)
res = recognize_paragraph(img, p, label_map={}); rc = reconstruct.from_result(res); print(rc["stats"])
assert crnn.greedy_decode(np.eye(4)[[0, 2, 2, 0, 3]])[0] == [1, 2]
m = {"class_000": "அ", "class_001": "ஆ"}; assert modern_tamil.convert_classes(["class_000", "class_001", "class_005"], m) == "அஆ<class_005>"
print(analysis.extract("Rajaraja built Brihadisvara Temple in 1010 CE"))
print("ALL OK")
