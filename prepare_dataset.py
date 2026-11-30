"""Kavettu AI - dataset cleaner / splitter / augmenter.

    python prepare_dataset.py --src dataset --out dataset_clean

What it does (in this order):
 1. Collects every image: class folders  AND  loose files at the top of dataset/ (label comes from the file name:
    'ம(19).jpg' -> 'ம', 'அ - Copy.jpg' -> 'அ').  Also repairs names that were mangled by zip tools ('#U0b85' -> 'அ').
 2. Cleans: unreadable/corrupt files, tiny images, byte-identical copies ('- Copy'), same image under two
    different labels (conflict -> dropped + reported), unknown labels (nu.jpg, thrla.jpg ... -> _review list).
 3. Groups near-duplicates (re-crops / re-screenshots of one carved letter) so a group NEVER lands in two splits.
 4. Splits per class into train / val / test (group-aware, about 70 / 15 / 15, tiny classes handled).
 5. Augments ONLY the train split (rotation, scale, shear, perspective, light, contrast, blur, noise, cutout, ...).
    NO mirror flips: flipping a glyph turns it into a different letter.
 6. Writes: out/{train,val,test}/<label>/*.png  (64x64 gray, same as config.IMG_SIZE),
    labels.csv, classes.json, label_map.json, dataset_report.md, preview_*.png

Only the standard project libs are needed: numpy, opencv-python, Pillow (matplotlib optional for preview).
"""
import os, re, io, csv, json, sys, shutil, hashlib, argparse, random, unicodedata, collections
import numpy as np
import cv2

for _s in (sys.stdout, sys.stderr):
    try: _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception: pass

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
SIZE = 64
MIN_SIDE = 10                       # smaller than this = unusable


# ----------------------------------------------------------------------------- names / labels
def decode_name(s):
    """'#U0b85' (zip tool escape) -> 'அ'."""
    return re.sub(r"#U([0-9a-fA-F]{4,5})", lambda m: chr(int(m.group(1), 16)), s)


def norm_label(s):
    s = unicodedata.normalize("NFC", decode_name(s)).strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*\band\b\s*", " and ", s)
    return s.replace(" ", "_")                      # same convention as dataset_io.class_key


def label_from_filename(fn):
    """'ம(19).jpg' / 'அ - Copy (2).jpg' / 'ஒ and ஓ(10).jpg' -> label text."""
    stem = os.path.splitext(decode_name(fn))[0]
    prev = None
    while prev != stem:                              # strip repeatedly: 'x(3) - Copy - Copy'
        prev = stem
        stem = re.sub(r"\s*-\s*Copy(\s*\(\d+\))?\s*$", "", stem, flags=re.I)
        stem = re.sub(r"\s*\(\d+\)\s*$", "", stem)
    return norm_label(stem)


def imread_any(path):
    try:
        im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except Exception:
        return None
    if im is None: return None
    if im.ndim == 3 and im.shape[2] == 4:            # transparent png -> white background
        a = im[:, :, 3:4].astype(np.float32) / 255
        im = (im[:, :, :3] * a + 255 * (1 - a)).astype(np.uint8)
    if im.dtype != np.uint8: im = np.clip(im, 0, 255).astype(np.uint8)
    return im


def to_gray(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im


def letterbox(g, size=SIZE):
    """Square, aspect preserved, border-colour padding (identical idea to dataset_io.letterbox_gray)."""
    h, w = g.shape
    s = size / max(h, w)
    nh, nw = max(int(round(h * s)), 1), max(int(round(w * s)), 1)
    g = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    fill = int(np.median(np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])))
    out = np.full((size, size), fill, np.uint8)
    y, x = (size - nh) // 2, (size - nw) // 2
    out[y:y + nh, x:x + nw] = g
    return out


def dhash(g):
    s = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (s[:, 1:] > s[:, :-1]).flatten()


# ----------------------------------------------------------------------------- 1. collect + 2. clean
def collect(src):
    """-> list of (path, label_or_None, origin)  origin = 'folder' | 'filename'"""
    items = []
    for r, dirs, files in os.walk(src):
        dirs.sort()
        rel = os.path.relpath(r, src)
        for f in sorted(files):
            if not f.lower().endswith(IMG_EXTS): continue
            p = os.path.join(r, f)
            if rel == ".":
                items.append((p, label_from_filename(f), "filename"))
            else:
                top = rel.split(os.sep)[0]
                items.append((p, norm_label(top), "folder"))
    return items


def clean(items, log):
    rep = collections.OrderedDict(found=len(items), unreadable=[], too_small=[], exact_duplicates=0,
                                  label_conflicts=[], unknown_label=[])
    known = {l for _, l, o in items if o == "folder"}            # a label is 'known' if a class folder exists for it
    alias = {}                                                    # 'வெ' -> 'வெ_and_வே' (loose file names one half of a merged class)
    for k in known:
        for part in k.split("_and_"):
            alias.setdefault(part.strip("_"), k)
    tamil = re.compile(r"[\u0B80-\u0BFF]")
    loaded, by_md5 = [], collections.defaultdict(list)
    rep["new_classes_from_filenames"] = []
    for i, (p, lab, origin) in enumerate(items):
        if origin == "filename" and lab not in known:
            parts = sorted(x for x in lab.split("_and_") if x)
            hit = alias.get(lab) or next((k for k in known if sorted(k.split("_and_")) == parts), None)
            if hit: lab = hit                                     # 'கே_and_கெ' == 'கெ_and_கே'
            elif tamil.search(lab) and not re.search(r"[A-Za-z0-9,.]", lab):
                rep["new_classes_from_filenames"].append(lab)     # a real Tamil letter that just has no folder yet
            else:
                rep["unknown_label"].append(p); continue
            items[i] = (p, lab, origin)
        elif lab not in known and origin != "filename":
            rep["unknown_label"].append(p); continue
        im = imread_any(p)
        if im is None:
            rep["unreadable"].append(p); continue
        if min(im.shape[:2]) < MIN_SIDE:
            rep["too_small"].append(p); continue
        md5 = hashlib.md5(open(p, "rb").read()).hexdigest()
        by_md5[md5].append((p, lab, origin, im))
    for md5, lst in by_md5.items():
        labs = {l for _, l, _, _ in lst}
        if len(labs) > 1:
            folder_labs = {l for _, l, o, _ in lst if o == "folder"}
            if len(folder_labs) == 1:                             # loose file name vs curated class folder -> trust the folder
                lst = [t for t in lst if t[2] == "folder"]
                rep["conflicts_resolved_by_folder"] = rep.get("conflicts_resolved_by_folder", 0) + 1
            else:                                                 # two class folders disagree -> cannot trust either
                rep["label_conflicts"].append([p for p, *_ in lst]); continue
        lst.sort(key=lambda t: (t[2] != "folder", t[0]))          # prefer the copy that sits in a class folder
        rep["exact_duplicates"] += len(lst) - 1
        p, lab, origin, im = lst[0]
        loaded.append({"path": p, "label": lab, "img": im, "md5": md5})
    # same-size, same-pixels but different bytes (re-saved jpg) are caught by the near-duplicate grouping below
    return loaded, rep


# ----------------------------------------------------------------------------- 3. groups  4. split
def group_near_duplicates(recs, max_bits=6):
    """Union images of the same class whose dHash differs by <= max_bits  (re-crops of one carved letter)."""
    parent = list(range(len(recs)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    by_label = collections.defaultdict(list)
    for i, r in enumerate(recs):
        r["hash"] = dhash(letterbox(to_gray(r["img"])))
        by_label[r["label"]].append(i)
    for lab, idx in by_label.items():
        H = np.stack([recs[i]["hash"] for i in idx]).astype(np.int16)
        D = (H[:, None, :] != H[None, :, :]).sum(2)
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                if D[a, b] <= max_bits:
                    ra, rb = find(idx[a]), find(idx[b])
                    if ra != rb: parent[rb] = ra
    for i, r in enumerate(recs): r["group"] = find(i)
    return by_label


def split_class(groups, rng, val_frac=0.15, test_frac=0.15):
    """groups: list of group ids (each a near-duplicate bundle). -> (train, val, test) lists of group ids.
    1 group  -> train only (flagged)   2 groups -> 1 train + 1 test   3-4 -> test 1   >=5 -> val and test."""
    g = list(groups); rng.shuffle(g); n = len(g)
    if n == 1: return g, [], []
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac))) if n >= 5 else 0
    n_test = min(n_test, n - 1 - n_val)
    test, val, train = g[:n_test], g[n_test:n_test + n_val], g[n_test + n_val:]
    return train, val, test


# ----------------------------------------------------------------------------- 5. augmentation
def _rand(rng, a, b): return rng.uniform(a, b)


def augment(g, rng, size=SIZE):
    """g = gray uint8 at ORIGINAL resolution. Returns a 64x64 gray uint8 augmented version."""
    h, w = g.shape
    side = max(h, w)
    pad = int(side * 0.25) + 2
    fill = int(np.median(np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])))
    canvas = cv2.copyMakeBorder(g, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    H, W = canvas.shape
    cx, cy = W / 2, H / 2
    ang = _rand(rng, -14, 14); sc = _rand(rng, 0.82, 1.18)
    M = cv2.getRotationMatrix2D((cx, cy), ang, sc)
    M[0, 2] += _rand(rng, -0.08, 0.08) * side; M[1, 2] += _rand(rng, -0.08, 0.08) * side
    shear = _rand(rng, -0.15, 0.15); M[0, 1] += shear
    out = cv2.warpAffine(canvas, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.45:                                       # mild perspective (camera angle on the wall)
        d = 0.06 * min(W, H)
        src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        dst = src + np.float32([[rng.uniform(-d, d), rng.uniform(-d, d)] for _ in range(4)])
        out = cv2.warpPerspective(out, cv2.getPerspectiveTransform(src, dst), (W, H), borderMode=cv2.BORDER_REPLICATE)
    # crop back to roughly the glyph area (+ random margin) and letterbox
    m = int(side * _rand(rng, 0.0, 0.12))
    x0 = max(int(pad - m + _rand(rng, -0.04, 0.04) * side), 0); y0 = max(int(pad - m + _rand(rng, -0.04, 0.04) * side), 0)
    x1 = min(pad + w + m, W); y1 = min(pad + h + m, H)
    out = out[y0:y1, x0:x1] if (y1 - y0 > 4 and x1 - x0 > 4) else out
    out = letterbox(out, size).astype(np.float32)
    # photometric
    out = out * _rand(rng, 0.75, 1.25) + _rand(rng, -28, 28)                       # contrast / brightness
    if rng.random() < 0.5:                                                          # gamma
        out = 255 * (np.clip(out, 0, 255) / 255) ** _rand(rng, 0.7, 1.4)
    if rng.random() < 0.4:                                                          # uneven wall light
        gx = np.linspace(-1, 1, size)[None, :] * _rand(rng, -25, 25)
        gy = np.linspace(-1, 1, size)[:, None] * _rand(rng, -25, 25)
        out = out + gx + gy
    if rng.random() < 0.4:                                                          # stone grain
        n = rng.normal(0, 1, (size // 2, size // 2)).astype(np.float32)
        out = out + cv2.resize(n, (size, size), interpolation=cv2.INTER_CUBIC) * _rand(rng, 4, 12)
    if rng.random() < 0.6: out = out + rng.normal(0, _rand(rng, 1, 7), out.shape)   # sensor noise
    out = np.clip(out, 0, 255).astype(np.uint8)
    r = rng.random()
    if r < 0.25: out = cv2.GaussianBlur(out, (3, 3), _rand(rng, 0.4, 1.2))          # soft focus
    elif r < 0.35:                                                                   # motion blur
        k = rng.integers(3, 6); ker = np.zeros((k, k), np.float32); ker[k // 2, :] = 1 / k
        if rng.random() < 0.5: ker = ker.T
        out = cv2.filter2D(out, -1, ker)
    if rng.random() < 0.25:                                                          # local contrast (CLAHE)
        out = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(out)
    if rng.random() < 0.2:                                                           # tiny cutout = chipped stone
        s = int(size * _rand(rng, 0.08, 0.18)); x = rng.integers(0, size - s); y = rng.integers(0, size - s)
        out[y:y + s, x:x + s] = int(np.median(out))
    if rng.random() < 0.15:                                                          # jpeg artefacts
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 80))])
        out = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return out


# ----------------------------------------------------------------------------- previews / report
def make_preview(out, splits_by_label, classes, per_class=1, cols=14):
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return
    font = None
    for f in ("/usr/share/fonts/truetype/freefont/FreeSerif.ttf", "C:/Windows/Fonts/Nirmala.ttc", "C:/Windows/Fonts/latha.ttf",
              "/usr/share/fonts/truetype/noto/NotoSansTamil-Regular.ttf", "/System/Library/Fonts/Supplemental/Tamil Sangam MN.ttc"):
        if os.path.exists(f):
            try: font = ImageFont.truetype(f, 13); break
            except Exception: pass
    cell_w, cell_h = 76, 90
    rows = (len(classes) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white"); d = ImageDraw.Draw(sheet)
    for i, c in enumerate(classes):
        paths = splits_by_label.get(c, [])
        x, y = (i % cols) * cell_w, (i // cols) * cell_h
        if paths:
            im = Image.open(paths[0]).convert("RGB"); sheet.paste(im.resize((SIZE, SIZE)), (x + 6, y + 2))
        d.text((x + 6, y + 68), c.replace("_and_", "/")[:9], fill=(139, 26, 26), font=font)
    sheet.save(os.path.join(out, "preview_all_classes.png"))


def write_report(out, rep, stats, classes, counts, info):
    L = ["# Kavettu AI - clean dataset report", "",
         f"Source images found: **{rep['found']}**  ->  usable unique images: **{info['usable']}**", "",
         "## What was removed", "",
         f"- unreadable / corrupt files: {len(rep['unreadable'])}",
         f"- too small (< {MIN_SIDE}px): {len(rep['too_small'])}",
         f"- exact duplicates ('- Copy' files etc.): {rep['exact_duplicates']}",
         f"- same picture under two different class FOLDERS (dropped): {len(rep['label_conflicts'])}",
         f"- same picture as a loose file name vs a class folder (folder trusted, please double-check): {rep.get('conflicts_resolved_by_folder', 0)}",
         f"- unknown label / needs your check (see `_review.txt`): {len(rep['unknown_label'])}",
         f"- new classes created from loose file names: {', '.join(sorted(set(rep['new_classes_from_filenames']))) or 'none'}", "",
         "## Split (real images only, before augmentation)", "",
         f"- train: **{stats['train_real']}**   val: **{stats['val']}**   test: **{stats['test']}**",
         f"- train augmented copies added: **{stats['train_aug']}**  -> train total **{stats['train_real'] + stats['train_aug']}**",
         f"- classes: {len(classes)}  |  classes with no test image (only 1 real image): {len(info['no_test'])}", "",
         "## Per class", "", "| class | train real | train aug | val | test |", "|---|---:|---:|---:|---:|"]
    for c in classes:
        k = counts[c]; L.append(f"| {c.replace('_and_', '/')} | {k['train_real']} | {k['train_aug']} | {k['val']} | {k['test']} |")
    L += ["", "## Weak classes (collect more real photos for these)", ""]
    weak = [c for c in classes if counts[c]["train_real"] + counts[c]["val"] + counts[c]["test"] <= 3]
    L.append(", ".join(w.replace("_and_", "/") for w in weak) or "none")
    L += ["", "Augmented images only multiply the variety of what you already have; they do not replace new real photos.",
          "Test and val contain real images only - never augmented - so the accuracy you measure is honest."]
    open(os.path.join(out, "dataset_report.md"), "w", encoding="utf-8").write("\n".join(L))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="dataset"); ap.add_argument("--out", default="dataset_clean")
    ap.add_argument("--train-target", type=int, default=80, help="augment each class's TRAIN split up to this many images")
    ap.add_argument("--max-aug-per-image", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ascii-folders", action="store_true", help="folders class_000.. instead of Tamil names (label_map.json maps them back)")
    ap.add_argument("--keep-existing", action="store_true", help="do not delete --out first")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed); prng = random.Random(a.seed)
    if os.path.isdir(a.out) and not a.keep_existing: shutil.rmtree(a.out)
    os.makedirs(a.out, exist_ok=True)

    items = collect(a.src)
    print(f"found {len(items)} image files")
    recs, rep = clean(items, print)
    print(f"usable unique: {len(recs)} | unreadable {len(rep['unreadable'])} | exact dup {rep['exact_duplicates']} | "
          f"conflicts {len(rep['label_conflicts'])} | unknown label {len(rep['unknown_label'])}")
    by_label = group_near_duplicates(recs)
    classes = sorted(by_label)
    folder = {c: (f"class_{i:03d}" if a.ascii_folders else c) for i, c in enumerate(classes)}

    split_of = {}
    for c in classes:
        gids = sorted({recs[i]["group"] for i in by_label[c]})
        tr, va, te = split_class(gids, prng)
        for g_, s in ((tr, "train"), (va, "val"), (te, "test")):
            for g in g_: split_of[(c, g)] = s

    counts = {c: dict(train_real=0, train_aug=0, val=0, test=0) for c in classes}
    rows, preview = [], collections.defaultdict(list)
    serial = collections.Counter()

    def save(img, split, c, kind, src_path):
        serial[(split, c)] += 1
        d = os.path.join(a.out, split, folder[c]); os.makedirs(d, exist_ok=True)
        fn = f"{kind}_{serial[(split, c)]:04d}.png"
        cv2.imencode(".png", img)[1].tofile(os.path.join(d, fn))
        rows.append([f"{split}/{folder[c]}/{fn}", split, folder[c], c.replace("_and_", "/"), kind, decode_name(os.path.relpath(src_path, a.src))])
        return os.path.join(d, fn)

    train_pool = collections.defaultdict(list)
    for r in recs:
        c = r["label"]; s = split_of[(c, r["group"])]
        g = to_gray(r["img"]); p = save(letterbox(g), s, c, "real", r["path"])
        counts[c]["train_real" if s == "train" else s] += 1
        if s == "train": train_pool[c].append(g)
        preview[c].append(p)
    for c in classes:                                            # augmentation: TRAIN only
        pool = train_pool[c]; need = max(a.train_target - len(pool), 0)
        need = min(need, len(pool) * a.max_aug_per_image)
        for k in range(need):
            save(augment(pool[k % len(pool)], rng), "train", c, "aug", a.src)
        counts[c]["train_aug"] = need

    stats = dict(train_real=sum(v["train_real"] for v in counts.values()), val=sum(v["val"] for v in counts.values()),
                 test=sum(v["test"] for v in counts.values()), train_aug=sum(v["train_aug"] for v in counts.values()))
    with open(os.path.join(a.out, "labels.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["file", "split", "class_folder", "label", "type", "source"]); w.writerows(rows)
    json.dump({"classes": [folder[c] for c in classes], "labels": {folder[c]: c.replace("_and_", "/") for c in classes},
               "size": SIZE, "channels": 1}, open(os.path.join(a.out, "classes.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    lm = {folder[c]: re.sub(r"_and_", "/", c) for c in classes}
    json.dump(lm, open(os.path.join(a.out, "label_map.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(os.path.join(a.out, "_review.txt"), "w", encoding="utf-8") as f:
        f.write("Files whose label could not be decided (rename them to the letter, e.g. 'ம(3).jpg', or put them in a class folder):\n")
        f.writelines(f"  {p}\n" for p in rep["unknown_label"])
        f.write("\nUnreadable / corrupt:\n"); f.writelines(f"  {p}\n" for p in rep["unreadable"])
        f.write("\nSame picture under different labels (check which is right):\n")
        f.writelines("  " + " | ".join(g) + "\n" for g in rep["label_conflicts"])
    info = {"usable": len(recs), "no_test": [c for c in classes if counts[c]["test"] == 0]}
    make_preview(a.out, {folder_to: [p for p in preview[c]] for c, folder_to in zip(classes, classes)}, classes)
    write_report(a.out, rep, stats, classes, counts, info)
    print(json.dumps({"classes": len(classes), **stats, "classes_without_test": len(info["no_test"])}, ensure_ascii=False))
    print(f"done -> {a.out}   (set KAVETTU_DATASET={a.out})")


if __name__ == "__main__":
    main()
