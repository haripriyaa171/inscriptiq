"""Character classifier for REAL stone-photo glyphs (grayscale 64x64, no binarisation).
Why no binarisation: your dataset images are textured colour photos of carvings; Otsu
thresholding destroys the stroke information. Per-image standardisation happens INSIDE the
model (LayerNormalization over H,W,C), so training and inference see identical inputs.

Routes
  * Keras CNN / EfficientNetB0 (main, needs tensorflow)           -> char_classifier.keras
  * HOG + SVM/RF/KNN (scikit-learn, no tensorflow, used by ML Lab) -> char_classifier_sklearn.joblib
Both expose  .predict(list_of_gray_crops) -> [(class, conf, top3)]  and  .input_kind == 'gray'"""
import os, json, warnings
import cv2
import numpy as np
from config import *
from dataset_io import letterbox_gray
warnings.filterwarnings("ignore", category=FutureWarning)

# ------------------------------------------------------------------ features (sklearn route)
_HOG = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)


def hog_features(X):
    """X uint8 (N,64,64) -> (N,1764) HOG on CLAHE-equalised images."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    return np.array([_HOG.compute(clahe.apply(x)).ravel() for x in X], np.float32)


def make_sklearn(name):
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if name == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale", probability=True))
    if name == "rf":
        return RandomForestClassifier(300, n_jobs=-1, random_state=0)
    if name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(3, weights="distance"))
    raise ValueError(name)


# ------------------------------------------------------------------ keras route
def build_model(n_classes, arch="cnn", size=IMG_SIZE):
    from tensorflow import keras
    L = keras.layers
    inp = L.Input((size, size, 1))
    x = inp
    # augmentation layers are active only during fit()
    x = L.RandomRotation(0.025)(x); x = L.RandomTranslation(0.06, 0.06)(x)
    x = L.RandomZoom(0.1)(x); x = L.RandomContrast(0.25)(x)
    if arch == "efficientnet":
        x = L.Concatenate()([x, x, x]); x = L.Resizing(96, 96)(x)
        base = keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=(96, 96, 3))
        x = base(x); x = L.GlobalAveragePooling2D()(x)
    else:
        x = L.LayerNormalization(axis=[1, 2, 3], center=False, scale=False)(x)   # per-image standardise
        for f in (32, 64, 128):
            x = L.Conv2D(f, 3, padding="same", activation="relu")(x); x = L.BatchNormalization()(x)
            x = L.Conv2D(f, 3, padding="same", activation="relu")(x); x = L.MaxPool2D()(x); x = L.Dropout(0.15)(x)
        x = L.Conv2D(256, 3, padding="same", activation="relu")(x); x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.4)(x); x = L.Dense(256, activation="relu")(x); x = L.Dropout(0.3)(x)
    out = L.Dense(n_classes, activation="softmax")(x)
    m = keras.Model(inp, out)
    m.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy",
              metrics=["accuracy", keras.metrics.SparseTopKCategoricalAccuracy(3, name="top3")])
    return m


# ------------------------------------------------------------------ predictors
def _topk(P, classes, idx_map=None):
    out = []
    for p in P:
        top = np.argsort(p)[::-1][:3]
        ci = (lambda t: idx_map[t]) if idx_map is not None else (lambda t: t)
        out.append((classes[ci(top[0])], float(p[top[0]]), [(classes[ci(t)], float(p[t])) for t in top]))
    return out


class KerasPredictor:
    input_kind = "gray"
    name = "Keras CNN"

    def __init__(self, path=KERAS_MODEL_PATH):
        from tensorflow import keras
        self.model = keras.models.load_model(path)
        self.classes = json.load(open(CLASSES_PATH, encoding="utf-8"))["classes"]

    def predict(self, crops):
        if not len(crops): return []
        X = np.array([letterbox_gray(c) for c in crops], np.float32)[..., None]
        return _topk(self.model.predict(X, verbose=0), self.classes)


class SklearnPredictor:
    input_kind = "gray"
    name = "HOG + scikit-learn"

    def __init__(self, path=SKLEARN_MODEL_PATH):
        import joblib
        d = joblib.load(path)
        self.model, self.classes, self.algo = d["model"], d["classes"], d.get("algo", "svm")
        self.name = f"HOG + {self.algo.upper()}"

    def predict(self, crops):
        if not len(crops): return []
        F = hog_features(np.array([letterbox_gray(c) for c in crops]))
        P = self.model.predict_proba(F)
        return _topk(P, self.classes, idx_map=list(self.model.classes_) if hasattr(self.model, "classes_") else None)


def load_predictor():
    """Best available trained model, else None."""
    if os.path.exists(KERAS_MODEL_PATH) and os.path.exists(CLASSES_PATH):
        try:
            return KerasPredictor()
        except Exception:
            pass
    if os.path.exists(SKLEARN_MODEL_PATH):
        return SklearnPredictor()
    return None


def model_status():
    return {"keras": os.path.exists(KERAS_MODEL_PATH), "sklearn": os.path.exists(SKLEARN_MODEL_PATH),
            "metrics": json.load(open(METRICS_PATH, encoding="utf-8")) if os.path.exists(METRICS_PATH) else None}
