"""Dataset discovery + loading. Handles flat, train/test, train/val/test, and
extra wrapper folders (e.g. test/test/class_000 after unzipping)."""
import os, re, hashlib, unicodedata
import cv2
import numpy as np
from config import *

SPLIT_WORDS = {"train": "train", "training": "train", "val": "val", "valid": "val",
               "validation": "val", "test": "test", "testing": "test"}


def imread_unicode(path, flags=cv2.IMREAD_UNCHANGED):
    try:
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8), flags)
    except Exception:
        return None


def class_key(name):
    """Folder name -> class id. Tamil names are kept; spaces become '_' (so 'எ and ஏ' -> 'எ_and_ஏ'
    and class sequences can still be written space-separated)."""
    return re.sub(r"\s+", "_", unicodedata.normalize("NFC", name.strip()))


DEDUP = {"removed": 0}


def _images(d):
    return sorted(f for f in os.listdir(d) if f.lower().endswith(IMG_EXTS))


def discover(root=None):
    """-> {split: {class_name: [file paths]}}.  A 'class folder' is any folder that directly
    contains images; its parent folder decides the split (train/val/test words, else 'all')."""
    root = root or DATASET_DIR
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Dataset folder not found: {root}")
    by_parent = {}
    for r, dirs, files in os.walk(root):
        dirs.sort()
        imgs = [f for f in files if f.lower().endswith(IMG_EXTS)]
        if imgs and os.path.abspath(r) != os.path.abspath(root):
            by_parent.setdefault(os.path.dirname(r), {})[class_key(os.path.basename(r))] = [os.path.join(r, f) for f in sorted(imgs)]
    out = {}
    for parent, classes in by_parent.items():
        rel = os.path.relpath(parent, root).replace("\\", "/").lower().split("/")
        split = next((SPLIT_WORDS[p] for p in reversed(rel) if p in SPLIT_WORDS), "all")
        bucket = out.setdefault(split, {})
        for c, v in classes.items():
            bucket[c] = bucket.get(c, []) + v
    return out


def all_classes(splits):
    return sorted({c for s in splits.values() for c in s})


def letterbox_gray(img, size=IMG_SIZE):
    """Any image -> square uint8 gray, aspect preserved, border-colour padding
    (the dataset itself uses flat padded borders)."""
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 4:
        a = img[:, :, 3:4].astype(np.float32) / 255
        img = (img[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    if g.dtype != np.uint8:
        g = np.clip(g, 0, 255).astype(np.uint8)
    h, w = g.shape
    if h == size and w == size:
        return g
    s = size / max(h, w)
    nh, nw = max(int(round(h * s)), 1), max(int(round(w * s)), 1)
    g = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    fill = int(np.median(np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])))
    canvas = np.full((size, size), fill, np.uint8)
    y, x = (size - nh) // 2, (size - nw) // 2
    canvas[y:y + nh, x:x + nw] = g
    return canvas


def load_split(files_by_class, classes, size=IMG_SIZE, limit_per_class=None, dedupe=True):
    """-> X uint8 (N,size,size), y int (N,), paths.  dedupe: byte-identical files ('x - Copy.jpg') are loaded once."""
    idx = {c: i for i, c in enumerate(classes)}
    X, y, P, seen = [], [], [], set()
    for c, files in files_by_class.items():
        if c not in idx:
            continue
        for p in (files[:limit_per_class] if limit_per_class else files):
            if dedupe:
                h = hashlib.md5(open(p, "rb").read()).hexdigest()
                if h in seen:
                    DEDUP["removed"] += 1; continue
                seen.add(h)
            g = letterbox_gray(imread_unicode(p), size)
            if g is not None:
                X.append(g); y.append(idx[c]); P.append(p)
    return np.array(X, np.uint8).reshape(-1, size, size), np.array(y, int), P


def dhash_bits(g):
    """64-bit difference hash of a gray image (robust to resizing / tiny brightness changes)."""
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (s[:, 1:] > s[:, :-1]).flatten().astype(np.float32)


def near_dup_groups(X, y, max_bits=8, max_class=4000):
    """Group id per image: images of the SAME class whose dHash differs by <= max_bits share a group
    (re-crops / re-screenshots of one stone letter). Used so a group never lands in two splits."""
    grp = np.arange(len(y))

    def find(a):
        while grp[a] != a:
            grp[a] = grp[grp[a]]; a = grp[a]
        return a
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if len(idx) < 2 or len(idx) > max_class: continue
        H = np.stack([dhash_bits(X[i]) for i in idx])
        D = H @ (1 - H).T + (1 - H) @ H.T
        for a, b in zip(*np.where(np.triu(D <= max_bits, 1))):
            ra, rb = find(idx[a]), find(idx[b])
            if ra != rb: grp[rb] = ra
    return np.array([find(i) for i in range(len(y))])


def stratified_split(y, val=0.15, seed=42, groups=None):
    """Per-class split. With groups, near-duplicates stay together (no train/val/test leakage)."""
    rng = np.random.RandomState(seed)
    tr, va = [], []
    for c in np.unique(y):
        i = np.where(y == c)[0]
        k = int(round(len(i) * val)) if len(i) >= 3 else 0     # tiny classes stay in train
        if groups is None:
            rng.shuffle(i); va += list(i[:k]); tr += list(i[k:]); continue
        gs = np.unique(groups[i]); rng.shuffle(gs); taken = 0; vg = set()
        for g in gs:
            n = int((groups[i] == g).sum())
            if taken < k and len(vg) < len(gs) - 1:      # always keep >= 1 group in train
                vg.add(g); taken += n
        for j in i: (va if groups[j] in vg else tr).append(j)
    return np.array(tr, int), np.array(va, int)


def load_all(root=None, val=0.15, size=IMG_SIZE):
    """Returns dict(classes, train=(X,y), val=(X,y), test=(X,y)|None, info).
    Split BEFORE any augmentation -> no leakage."""
    splits = discover(root)
    classes = all_classes(splits)
    DEDUP["removed"] = 0
    S = {k: load_split(v, classes, size) for k, v in splits.items()}
    info = {"splits": {k: int(len(v[1])) for k, v in S.items()}, "n_classes": len(classes),
            "exact_duplicates_removed": DEDUP["removed"]}
    if "train" in S:
        Xtr, ytr, _ = S["train"]
        if "val" in S:
            Xva, yva, _ = S["val"]
        else:
            a, b = stratified_split(ytr, val, groups=near_dup_groups(Xtr, ytr))
            Xva, yva, Xtr, ytr = Xtr[b], ytr[b], Xtr[a], ytr[a]
        test = (S["test"][0], S["test"][1]) if "test" in S else None
    elif "all" in S:                              # flat folder -> train/val/test = 70/15/15
        X, y, _ = S["all"]
        gr = near_dup_groups(X, y)
        info["near_duplicate_images_kept_together"] = int(len(y) - len(np.unique(gr)))
        a, rest = stratified_split(y, 0.30, groups=gr)
        r2, r3 = stratified_split(y[rest], 0.5, groups=gr[rest])
        Xtr, ytr = X[a], y[a]; Xva, yva = X[rest][r2], y[rest][r2]
        test = (X[rest][r3], y[rest][r3]); info["note"] = "flat dataset: split 70/15/15"
    elif "test" in S:                             # only a test folder (e.g. the sample zip)
        X, y, _ = S["test"]
        a, b = stratified_split(y, 0.3)
        Xtr, ytr, Xva, yva, test = X[a], y[a], X[b], y[b], None
        info["note"] = "ONLY a test folder found -> using it as a tiny smoke-test dataset"
    else:
        raise RuntimeError("No images found in dataset folder.")
    info.update(train=int(len(ytr)), val=int(len(yva)), test=int(len(test[1])) if test else 0)
    return {"classes": classes, "train": (Xtr, ytr), "val": (Xva, yva), "test": test, "info": info}


def md5_index(splits):
    seen = {}
    for s, cl in splits.items():
        for c, fs in cl.items():
            for p in fs:
                seen.setdefault(hashlib.md5(open(p, "rb").read()).hexdigest(), []).append((s, c, p))
    return seen
