"""Shared Streamlit helpers (image state, cached models, dataset index)."""
import os, json, random
import cv2, numpy as np, streamlit as st
from config import *
import dataset_io as dio
import classifier

SS = st.session_state


def uid():
    return (SS.get("user") or {}).get("id", 0)          # 0 = guest


@st.cache_resource
def predictor():
    return classifier.load_predictor()


@st.cache_resource
def crnn_predictor():
    import crnn
    return crnn.CRNNPredictor() if crnn.available() else None


@st.cache_data(show_spinner=False)
def files_index():
    try:
        return dio.discover()
    except Exception:
        return {}


def class_list():
    idx = files_index()
    return dio.all_classes(idx) if idx else (json.load(open(CLASSES_PATH, encoding="utf-8"))["classes"] if os.path.exists(CLASSES_PATH) else [])


def sample_path(cls, prefer=("train", "all", "val", "test")):
    idx = files_index()
    for s in list(prefer) + list(idx):
        fs = idx.get(s, {}).get(cls)
        if fs: return random.choice(fs)
    return None


def load_rgb(path):
    g = dio.imread_unicode(path, cv2.IMREAD_COLOR)
    return None if g is None else cv2.cvtColor(g, cv2.COLOR_BGR2RGB)


def decode_upload(up):
    return cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


def inscription_files():
    if not os.path.isdir(INSCRIPTION_DIR): return []
    return sorted(os.path.join(r, f) for r, _, fs in os.walk(INSCRIPTION_DIR) for f in fs if f.lower().endswith(IMG_EXTS))


def current_image(label="Inscription image", key="up"):
    """Uploader that falls back to the image already in the session (shared by all module pages)."""
    up = st.file_uploader(label, type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"], key=key)
    if up is not None:
        img = decode_upload(up)
        if img is None: st.error("Image padikka mudiyala."); return None
        SS["img"] = img; SS["img_name"] = up.name
    files = inscription_files()
    if files:
        with st.expander(f"...or pick a photo from your inscription folder ({len(files)})"):
            f = st.selectbox("Photo", files, format_func=os.path.basename, key=key + "_pick")
            if st.button("Use this photo", key=key + "_use"):
                im = dio.imread_unicode(f, cv2.IMREAD_COLOR)
                if im is None: st.error("Image padikka mudiyala.")
                else: SS["img"] = im; SS["img_name"] = os.path.basename(f); st.rerun()
    img = SS.get("img")
    if img is not None and up is None:
        c1, c2 = st.columns([4, 1])
        c1.caption(f"Using current image: {SS.get('img_name', 'image')}  (any module-la upload pannina idhu update aagum)")
        if c2.button("Clear", key=key + "_clr"): SS["img"] = None; st.rerun()
    return img


def need_model():
    p = predictor()
    if p is None:
        st.error("Trained model illa. 'Train Model' page-la train pannunga (illa `python train.py`).")
    return p


def header(no, title, what, tech):
    import theme
    theme.page_header(title, f"{what}  ·  {tech}", "sparkle")


def label_map():
    import modern_tamil
    return modern_tamil.effective_map(class_list() or None)


def banner():
    st.caption("Status: character recognition = trained on your isolated-glyph dataset. "
               "Paragraph accuracy on real inscription photos is NOT validated yet.")


def build_result_from_crnn(lines_cls_conf, lm, thr):
    """CRNN output -> same structure pipeline.recognize_paragraph returns."""
    lines = []
    for y, (seq, conf) in enumerate(lines_cls_conf):
        items = [{"class": c, "tamil": lm.get(c) or c, "conf": p, "uncertain": p < thr, "top3": [(c, p)],
                  "box": (0, y, 0, 0), "space_before": False} for c, p in zip(seq, conf)]
        lines.append({"items": items, "avg_conf": float(np.mean(conf)) if conf else 0.0})
    return lines
