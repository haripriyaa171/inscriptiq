"""Tamil-named folders ('அ', 'எ and ஏ'), '- Copy' duplicates, near-duplicate re-crops, no leakage, auto labels."""
import os, sys, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
tmp = tempfile.mkdtemp(); os.environ["KAVETTU_OUT"] = os.path.join(tmp, "out"); os.environ["KAVETTU_DATASET"] = os.path.join(tmp, "dataset")
import numpy as np, cv2
import dataset_io as dio, modern_tamil, dataset_analyzer
rng = np.random.RandomState(0)
names = ["அ", "ஆ", "எ and ஏ", "கா"]
for ci, n in enumerate(names):
    os.makedirs(os.path.join(tmp, "dataset", n))
    base = rng.randint(0, 255, (40, 30), np.uint8)
    for k in range(12):                                   # 12 different images per class
        im = np.full((40, 30), 120 + ci * 20, np.uint8)                       # smooth 'stroke' image, different per k
        for _ in range(3): cv2.line(im, tuple(int(v) for v in rng.randint(2, 28, 2)), tuple(int(v) for v in rng.randint(2, 38, 2)), 30, 2)
        cv2.imencode(".png", im)[1].tofile(os.path.join(tmp, "dataset", n, f"s{k}.png"))
    shutil.copy(os.path.join(tmp, "dataset", n, "s0.png"), os.path.join(tmp, "dataset", n, "s0 - Copy.png"))   # exact copy
    shutil.copy(os.path.join(tmp, "dataset", n, "s1.png"), os.path.join(tmp, "dataset", n, "s1 - Copy (2).png"))
    im = cv2.imdecode(np.fromfile(os.path.join(tmp, "dataset", n, "s2.png"), np.uint8), 0)
    cv2.imencode(".png", cv2.resize(im[1:-1, 1:-1], (30, 40)))[1].tofile(os.path.join(tmp, "dataset", n, "s2_recrop.png"))  # near duplicate
D = dio.load_all()
assert D["classes"] == sorted(["அ", "ஆ", "எ_and_ஏ", "கா"]), D["classes"]
assert D["info"]["exact_duplicates_removed"] == 8, D["info"]
assert D["info"]["near_duplicate_images_kept_together"] >= 4, D["info"]          # the re-crops were grouped
assert sum(D["info"][k] for k in ("train", "val", "test")) == 4 * 13, D["info"]          # 12 + recrop, copies dropped
assert modern_tamil.auto_label("எ_and_ஏ") == "எ/ஏ" and modern_tamil.auto_label("கா") == "கா" and modern_tamil.auto_label("class_012") == ""
assert modern_tamil.effective_map(D["classes"])["அ"] == "அ"
# near-duplicates must not be split apart
paths = dio.discover()["all"]
Xa, ya, Pa = dio.load_split(paths, D["classes"])
g = dio.near_dup_groups(Xa, ya)
tr, rest = dio.stratified_split(ya, 0.3, groups=g)
assert not (set(g[tr]) & set(g[rest])), "near-duplicate groups leaked across splits"
rep = dataset_analyzer.analyze()
assert rep["merged_classes"] == ["எ_and_ஏ"] and rep["duplicates_within"], rep["warnings"]
print("TAMIL DATASET OK", D["info"])
