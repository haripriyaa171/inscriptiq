"""Central config. Set KAVETTU_DATASET to your dataset root.
Supported layouts (auto-detected, see dataset_io.py):
  dataset/class_000/*.png                      (flat  -> auto train/val split)
  dataset/train/class_000/*.png + dataset/test/class_000/*.png   (pre-split)
  dataset/train, dataset/val, dataset/test     (pre-split with validation)"""
import os, sys

for _s in (sys.stdout, sys.stderr):                 # Tamil folder names must print on Windows consoles / log files
    try: _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception: pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(BASE_DIR, ".env")                           # put ANTHROPIC_API_KEY=... in this file


def _load_env(path=ENV_PATH):
    """Tiny .env reader (no extra package). Real environment variables win over the file."""
    if not os.path.exists(path): return
    for line in open(path, encoding="utf-8-sig"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1); v = v.strip().strip("\"'")
            if v and not v.upper().startswith("PASTE") and "xxxx" not in v: os.environ.setdefault(k.strip(), v)   # ignore the placeholder


_load_env()

DATASET_DIR = os.environ.get("KAVETTU_DATASET") or ("dataset_clean" if os.path.isdir("dataset_clean") and not os.path.isdir("dataset") else "dataset")          # your glyph dataset: dataset/அ/*.png ... (or dataset/train + dataset/test)
INSCRIPTION_DIR = os.environ.get("KAVETTU_INSCRIPTIONS", "inscription")   # real wall photos (no labels): Scan demo + line cropping
OUTPUT_DIR = os.environ.get("KAVETTU_OUT", "outputs")
KB_DIR = os.environ.get("KAVETTU_KB", "knowledge")

KERAS_MODEL_PATH = os.path.join(OUTPUT_DIR, "char_classifier.keras")
SKLEARN_MODEL_PATH = os.path.join(OUTPUT_DIR, "char_classifier_sklearn.joblib")
MODEL_PATH = KERAS_MODEL_PATH                       # kept for old imports
CLASSES_PATH = os.path.join(OUTPUT_DIR, "classes.json")
METRICS_PATH = os.path.join(OUTPUT_DIR, "train_metrics.json")
CRNN_PATH = os.path.join(OUTPUT_DIR, "crnn.keras")
CRNN_META_PATH = os.path.join(OUTPUT_DIR, "crnn_meta.json")
DETECTOR_PATH = os.path.join(OUTPUT_DIR, "detector.pt")   # optional YOLO / RT-DETR weights
def _find_detector():
    """outputs/letter_detector_rfdetr.pth is the default; also found in the project folder, assets/ or models/."""
    name = "letter_detector_rfdetr.pth"
    for d in (OUTPUT_DIR, BASE_DIR, os.path.join(BASE_DIR, "outputs"), os.path.join(BASE_DIR, "assets"), os.path.join(BASE_DIR, "models"), "."):
        if os.path.exists(os.path.join(d, name)): return os.path.join(d, name)
    return os.path.join(OUTPUT_DIR, name)


RFDETR_PATH = os.environ.get("KAVETTU_RFDETR") or _find_detector()   # your trained RF-DETR LETTER detector
LABEL_MAP_PATH = "label_map.json"                   # class folder -> Modern Tamil text
SYNTH_DIR = os.path.join(OUTPUT_DIR, "synthetic")
TILE_DIR = os.path.join(OUTPUT_DIR, "tile_lines")

IMG_SIZE = 64            # classifier input (square, grayscale)
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
CONF_THRESHOLD = 0.60    # below this -> marked uncertain
os.makedirs(OUTPUT_DIR, exist_ok=True)
