"""Dataset audit: per-split counts, empty classes, corrupted files, duplicates (incl. TRAIN/TEST LEAKAGE),
image sizes, imbalance. Writes outputs/dataset_audit.json and a label_map.json template."""
import os, json, hashlib
import numpy as np
from config import *
import dataset_io as dio
import modern_tamil


def analyze(root=None, write_label_map=True):
    root = root or DATASET_DIR
    splits = dio.discover(root)
    classes = dio.all_classes(splits)
    rep = {"root": root, "splits": {}, "corrupted": [], "duplicates_within": [], "leakage_across_splits": [],
           "warnings": [], "classes": {}, "merged_classes": [], "near_duplicate_leakage": []}
    hashes = {}                                   # (split, class) -> [(path, dHash bits)]
    seen, sizes = {}, {}
    for s, cl in splits.items():
        counts = {}
        for c, files in cl.items():
            ok = 0
            for p in files:
                img = dio.imread_unicode(p)
                if img is None: rep["corrupted"].append(p); continue
                ok += 1; sizes[img.shape[:2]] = sizes.get(img.shape[:2], 0) + 1
                hashes.setdefault((s, c), []).append((p, dio.dhash_bits(dio.letterbox_gray(img))))
                h = hashlib.md5(open(p, "rb").read()).hexdigest()
                if h in seen:
                    (rep["duplicates_within"] if seen[h][0] == s else rep["leakage_across_splits"]).append([seen[h][2], p])
                else:
                    seen[h] = (s, c, p)
            counts[c] = ok
        rep["splits"][s] = {"classes_with_images": len(counts), "images": sum(counts.values()),
                            "min": min(counts.values()) if counts else 0, "max": max(counts.values()) if counts else 0}
        for c, n in counts.items():
            rep["classes"][c] = rep["classes"].get(c, 0) + n
    tr = splits.get("train") or splits.get("all") or (next(iter(splits.values())) if splits else {})
    tcount = {c: len(v) for c, v in tr.items()}
    if tcount:
        mx, mn = max(tcount.values()), min(tcount.values())
        rep["summary"] = {"num_classes": len(classes), "total_images": sum(rep["classes"].values()),
                          "train_min": mn, "train_max": mx, "imbalance_ratio": round(mx / max(mn, 1), 1),
                          "top_image_sizes": [f"{h}x{w} ({n})" for (h, w), n in sorted(sizes.items(), key=lambda kv: -kv[1])[:3]]}
        if mx / max(mn, 1) > 3: rep["warnings"].append("Class imbalance > 3x: class weights are applied automatically in train.py.")
        if mn < 20: rep["warnings"].append("Some classes have < 20 train images: expect weak accuracy there.")
    rep["merged_classes"] = [c for c in classes if modern_tamil.is_merged(c)]
    if rep["merged_classes"]: rep["warnings"].append(f"{len(rep['merged_classes'])} folders contain two letters ({', '.join(rep['merged_classes'][:6])}): recognised as ONE class until you split them.")
    if rep["duplicates_within"]: rep["warnings"].append(f"{len(rep['duplicates_within'])} byte-identical copies inside one split (e.g. 'x - Copy.jpg'): training loads each only once.")
    # near-identical images (re-crops / re-screenshots) in DIFFERENT splits of the same class = leakage
    for c in classes:
        sp = [s for s in splits if (s, c) in hashes]
        for i, s1 in enumerate(sp):
            for s2 in sp[i + 1:]:
                A, B = hashes[(s1, c)], hashes[(s2, c)]
                Ha, Hb = np.stack([h for _, h in A]), np.stack([h for _, h in B])
                D = Ha @ (1 - Hb).T + (1 - Ha) @ Hb.T
                for x, y in zip(*np.where(D <= 8)):
                    if len(rep["near_duplicate_leakage"]) < 200: rep["near_duplicate_leakage"].append([A[x][0], B[y][0]])
    if rep["near_duplicate_leakage"]: rep["warnings"].append(f"{len(rep['near_duplicate_leakage'])}+ near-identical image pairs sit in different splits (e.g. train and test): test accuracy will look better than it is.")
    no_train = [c for c in classes if "train" in splits and c not in splits["train"]]
    if no_train: rep["warnings"].append(f"{len(no_train)} classes have NO train images: {no_train[:8]}...")
    if rep["leakage_across_splits"]: rep["warnings"].append(f"{len(rep['leakage_across_splits'])} identical images appear in more than one split (leakage) - remove them or test accuracy is inflated.")
    if rep["corrupted"]: rep["warnings"].append(f"{len(rep['corrupted'])} corrupted/unreadable files.")
    if len(splits) == 1 and "all" not in splits: rep["warnings"].append(f"Only a '{list(splits)[0]}' split was found.")
    json.dump(rep, open(os.path.join(OUTPUT_DIR, "dataset_audit.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    if write_label_map and not os.path.exists(LABEL_MAP_PATH):
        json.dump({c: modern_tamil.auto_label(c) for c in classes}, open(LABEL_MAP_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return rep


if __name__ == "__main__":
    r = analyze()
    print(json.dumps(r.get("summary", {}), indent=1, default=str)); print(json.dumps(r["splits"], indent=1))
    for w in r["warnings"]: print("WARNING:", w)
