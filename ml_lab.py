"""Category 2 - Machine Learning lab: compare SVM / Random Forest / KNN on HOG features,
inspect feature space (PCA), and evaluate uncertainty. Pure scikit-learn (no TensorFlow)."""
import time
import numpy as np
from classifier import hog_features, make_sklearn


def compare(D, algos=("svm", "rf", "knn"), eval_on="val"):
    (Xtr, ytr) = D["train"]
    Xev, yev = D[eval_on] if D.get(eval_on) is not None else D["val"]
    Ftr, Fev = hog_features(Xtr), hog_features(Xev)
    rows = []
    for a in algos:
        t0 = time.time(); clf = make_sklearn(a).fit(Ftr, ytr); fit_s = time.time() - t0
        P = clf.predict_proba(Fev); cl = np.array(clf.classes_)
        pred = cl[P.argmax(1)]
        top3 = np.mean([t in cl[np.argsort(p)[::-1][:3]] for t, p in zip(yev, P)])
        conf = P.max(1); ok = pred == yev
        rows.append({"algorithm": a.upper(), "accuracy %": float(round(100 * ok.mean(), 1)), "top-3 %": float(round(100 * top3, 1)),
                     "mean conf (correct)": round(float(conf[ok].mean()), 2) if ok.any() else None,
                     "mean conf (wrong)": round(float(conf[~ok].mean()), 2) if (~ok).any() else None,
                     "fit seconds": round(fit_s, 1)})
    return rows


def pca_2d(X, y, n=2000):
    from sklearn.decomposition import PCA
    i = np.random.RandomState(0).permutation(len(X))[:n]
    F = hog_features(X[i]); Z = PCA(2, random_state=0).fit_transform(F)
    return Z, y[i]
