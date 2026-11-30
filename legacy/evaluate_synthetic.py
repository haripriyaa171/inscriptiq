"""End-to-end test: synthetic paragraphs -> pipeline -> character accuracy (edit distance).
This measures SYNTHETIC performance only. Real inscription accuracy is NOT validated by this."""
import sys, json, random
import numpy as np
from config import *
import synthetic_generator as sg
from pipeline import recognize_paragraph


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[-1]


def evaluate(predictor, n=50, mode="paragraph", seed=123):
    random.seed(seed); np.random.seed(seed)
    bank = sg.GlyphBank()
    errs = tot = seg_ok = 0
    for _ in range(n):
        if mode == "paragraph":
            mask, labels = sg.render_paragraph(bank, n_lines=3)
        else:
            seq = [random.choice(bank.classes) for _ in range(12)]
            mask, _ = sg.render_line(bank, seq); labels = [seq]
        img = sg.mask_to_image(mask, dark_stone=random.random() < 0.3)
        res = recognize_paragraph(img, predictor, label_map={})
        truth = [c for l in labels for c in l]
        pred = [it["class"] for l in res["lines"] for it in l["items"]]
        errs += edit_distance(truth, pred); tot += len(truth)
        seg_ok += (len(pred) == len(truth))
    cer = errs / max(tot, 1)
    return {"samples": n, "char_error_rate": round(cer, 4), "char_accuracy": round(1 - cer, 4),
            "segmentation_count_match": round(seg_ok / n, 4)}


if __name__ == "__main__":
    from classifier import KerasPredictor
    print(json.dumps(evaluate(KerasPredictor()), indent=2))
