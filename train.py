"""Train the character classifier on YOUR dataset.
  python train.py                          # Keras CNN, 60 epochs max (early stopping)
  python train.py --arch efficientnet      # transfer learning (downloads ImageNet weights)
  python train.py --engine sklearn --algo svm   # no TensorFlow needed
Split BEFORE augmentation. Test split is used ONLY for the final report."""
import os, json, time, argparse
import numpy as np
from config import *
import dataset_io as dio


def report(y_true, y_pred, classes, top3=None):
    from sklearn.metrics import classification_report
    labs = sorted(set(y_true) | set(y_pred))
    r = classification_report(y_true, y_pred, labels=labs, target_names=[classes[i] for i in labs],
                              output_dict=True, zero_division=0)
    conf = {}
    for t, p in zip(y_true, y_pred):
        if t != p: conf[(classes[t], classes[p])] = conf.get((classes[t], classes[p]), 0) + 1
    top = sorted(conf.items(), key=lambda kv: -kv[1])[:15]
    return {"accuracy": float(np.mean(np.array(y_true) == np.array(y_pred))), "top3_accuracy": top3,
            "macro_f1": float(r["macro avg"]["f1-score"]),
            "per_class": {k: {m: float(v[m]) for m in ("precision", "recall", "f1-score", "support")}
                          for k, v in r.items() if k in classes},
            "top_confusions": [{"true": a, "pred": b, "count": n} for (a, b), n in top]}


def train_keras(D, epochs=60, arch="cnn", batch=128, log=print):
    from tensorflow import keras
    from sklearn.utils.class_weight import compute_class_weight
    classes = D["classes"]; (Xtr, ytr), (Xva, yva) = D["train"], D["val"]
    present = np.unique(ytr)
    cw = dict(zip(present.tolist(), compute_class_weight("balanced", classes=present, y=ytr)))
    sw = np.array([cw[int(c)] for c in ytr], np.float32)          # imbalance handling
    from classifier import build_model
    m = build_model(len(classes), arch)
    cb = [keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True, monitor="val_accuracy"),
          keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5, monitor="val_loss"),
          keras.callbacks.CSVLogger(os.path.join(OUTPUT_DIR, "training_log.csv"))]
    m.fit(Xtr[..., None], ytr, sample_weight=sw, validation_data=(Xva[..., None], yva),
          epochs=epochs, batch_size=batch, shuffle=True, callbacks=cb, verbose=2)
    m.save(KERAS_MODEL_PATH)

    def evaluate(X, y):
        P = m.predict(X[..., None], verbose=0)
        top3 = float(np.mean([t in np.argsort(p)[::-1][:3] for t, p in zip(y, P)]))
        return report(list(y), list(P.argmax(1)), classes, top3)
    return evaluate


def train_sklearn(D, algo="svm", log=print):
    import joblib
    from classifier import make_sklearn, hog_features
    classes = D["classes"]; (Xtr, ytr), (Xva, yva) = D["train"], D["val"]
    clf = make_sklearn(algo); clf.fit(hog_features(Xtr), ytr)
    joblib.dump({"model": clf, "classes": classes, "algo": algo}, SKLEARN_MODEL_PATH)
    def evaluate(X, y):
        P = clf.predict_proba(hog_features(X)); cl = list(clf.classes_)
        pred = [cl[i] for i in P.argmax(1)]
        top3 = float(np.mean([t in [cl[j] for j in np.argsort(p)[::-1][:3]] for t, p in zip(y, P)]))
        return report(list(y), pred, classes, top3)
    return evaluate


def main(engine="keras", arch="cnn", algo="svm", epochs=60, root=None, log=print):
    t0 = time.time()
    D = dio.load_all(root)
    log(f"dataset: {D['info']}")
    json.dump({"classes": D["classes"]}, open(CLASSES_PATH, "w", encoding="utf-8"), ensure_ascii=False)
    ev = train_keras(D, epochs, arch, log=log) if engine == "keras" else train_sklearn(D, algo, log=log)
    M = {"engine": engine, "arch": arch if engine == "keras" else algo, "info": D["info"],
         "val": ev(*D["val"]), "minutes": round((time.time() - t0) / 60, 2)}
    if D["test"] is not None and len(D["test"][1]):
        M["test"] = ev(*D["test"])
    json.dump({"classes": D["classes"], "val_accuracy": M["val"]["accuracy"]},
              open(CLASSES_PATH, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(M, open(METRICS_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"val acc {M['val']['accuracy']:.4f}  top3 {M['val']['top3_accuracy']:.4f}" +
        (f" | TEST acc {M['test']['accuracy']:.4f}" if "test" in M else " | (no test split found)"))
    return M


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="keras", choices=["keras", "sklearn"])
    ap.add_argument("--arch", default="cnn", choices=["cnn", "efficientnet"])
    ap.add_argument("--algo", default="svm", choices=["svm", "rf", "knn"])
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--dataset", default=None)
    a = ap.parse_args()
    main(a.engine, a.arch, a.algo, a.epochs, a.dataset)

