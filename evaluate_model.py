"""Evaluate any predictor on real labelled glyph images (test split preferred)."""
import numpy as np


def evaluate(predictor, X, y, classes, thresholds=(0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9)):
    preds = predictor.predict(list(X))
    pc = [classes.index(p[0]) if p[0] in classes else -1 for p in preds]
    conf = np.array([p[1] for p in preds]); y = np.array(y); pc = np.array(pc)
    correct = pc == y
    top3 = np.mean([classes[t] in [c for c, _ in p[2]] for t, p in zip(y, preds)])
    cov = []
    for th in thresholds:                                  # uncertainty evaluation: accuracy vs coverage
        m = conf >= th
        cov.append({"confidence >=": th, "kept %": float(round(100 * m.mean(), 1)),
                    "accuracy on kept %": float(round(100 * correct[m].mean(), 1)) if m.any() else None})
    per = {}
    for t in np.unique(y):
        m = y == t
        per[classes[t]] = {"n": int(m.sum()), "accuracy": round(float(correct[m].mean()), 3)}
    conf_pairs = {}
    for t, p, ok in zip(y, pc, correct):
        if not ok: conf_pairs[(classes[t], classes[p] if p >= 0 else "?")] = conf_pairs.get((classes[t], classes[p] if p >= 0 else "?"), 0) + 1
    return {"n": int(len(y)), "accuracy": float(correct.mean()), "top3_accuracy": float(top3),
            "mean_conf_correct": float(conf[correct].mean()) if correct.any() else None,
            "mean_conf_wrong": float(conf[~correct].mean()) if (~correct).any() else None,
            "coverage_table": cov, "per_class": per,
            "top_confusions": [{"true": a, "pred": b, "count": n} for (a, b), n in sorted(conf_pairs.items(), key=lambda kv: -kv[1])[:15]]}
