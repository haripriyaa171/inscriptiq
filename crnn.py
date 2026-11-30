"""Module 6 - Sequence OCR: CRNN (CNN + BiLSTM) + CTC. Reads a whole line without cutting characters.
Needs tensorflow. NOT run in the build sandbox (no TensorFlow there) - run `python crnn.py` on your machine.
Training lines are generated on the fly from your train-split glyphs (tile_lines.py); validation lines
come from your val-split glyphs, so the CER is not measured on glyphs seen in training."""
import os, json, random, time
import cv2
import numpy as np
from config import *
from tile_lines import LINE_H, LINE_W, bank, sample_batch


def build_crnn(n_classes):
    from tensorflow import keras
    L = keras.layers
    inp = L.Input((LINE_H, None, 1))
    x = inp                                              # already per-image standardised (norm_line)
    for f, pool in ((32, (2, 2)), (64, (2, 2)), (128, (2, 1)), (128, (2, 1))):
        x = L.Conv2D(f, 3, padding="same", activation="relu")(x); x = L.BatchNormalization()(x); x = L.MaxPool2D(pool)(x)
    x = L.Permute((2, 1, 3))(x)                         # (B, T, H', C)   H' = 48/2/2/2/2 = 3
    x = L.Reshape((-1, 3 * 128))(x)
    x = L.Dense(128, activation="relu")(x); x = L.Dropout(0.25)(x)
    x = L.Bidirectional(L.LSTM(128, return_sequences=True))(x)
    x = L.Bidirectional(L.LSTM(128, return_sequences=True))(x)
    out = L.Dense(n_classes + 1)(x)                     # logits; index 0 = CTC blank
    return keras.Model(inp, out)


def norm_line(img):
    """Per-image standardisation (done in numpy so the model accepts any line width)."""
    x = img.astype(np.float32)
    return (x - x.mean()) / (x.std() + 1e-6)


def greedy_decode(logits):
    """logits (T, C) -> (class ids (0-based), mean confidence of emitted symbols)."""
    p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    best = p.argmax(1); prev, ids, confs = 0, [], []
    for t, b in enumerate(best):
        if b != 0 and b != prev:
            ids.append(int(b) - 1); confs.append(float(p[t, b]))
        prev = b
    return ids, confs


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]; d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1])); prev = cur
    return d[-1]


def train(root=None, steps_per_epoch=60, epochs=40, batch=32, log=print):
    import tensorflow as tf
    from tensorflow import keras
    import dataset_io as dio
    D = dio.load_all(root); classes = D["classes"]; idx = {c: i for i, c in enumerate(classes)}
    tr_bank = bank(*D["train"], classes); va_bank = bank(*D["val"], classes)
    va_bank = {k: v for k, v in va_bank.items() if k in tr_bank} or tr_bank      # val glyphs (unseen images)
    model = build_crnn(len(classes))
    opt = keras.optimizers.Adam(1e-3)
    T = LINE_W // 4

    @tf.function
    def step(x, lab, lab_len):
        with tf.GradientTape() as tape:
            logits = model(x, training=True)
            loss = tf.reduce_mean(tf.nn.ctc_loss(labels=lab, logits=logits, label_length=lab_len,
                                                 logit_length=tf.fill([tf.shape(x)[0]], T),
                                                 logits_time_major=False, blank_index=0))
        opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss

    def make(bk, n):
        imgs, labs = sample_batch(bk, n)
        L = max(len(l) for l in labs)
        dense = np.zeros((n, L), np.int32)
        for i, l in enumerate(labs): dense[i, :len(l)] = [idx[c] + 1 for c in l]
        return np.array([norm_line(i) for i in imgs])[..., None], dense, np.array([len(l) for l in labs], np.int32), labs

    best = 9.9
    for ep in range(epochs):
        t0 = time.time(); ls = []
        for _ in range(steps_per_epoch):
            x, lab, ll, _ = make(tr_bank, batch); ls.append(float(step(x, lab, ll)))
        x, _, _, labs = make(va_bank, 128)
        pred = model.predict(x, verbose=0)
        errs = tot = 0
        for lg, truth in zip(pred, labs):
            ids, _ = greedy_decode(lg); errs += edit_distance([classes[i] for i in ids], truth); tot += len(truth)
        cer = errs / max(tot, 1)
        log(f"epoch {ep+1}/{epochs} ctc_loss {np.mean(ls):.3f}  val CER {cer:.3f}  ({time.time()-t0:.0f}s)")
        if cer < best:
            best = cer; model.save(CRNN_PATH)
            json.dump({"classes": classes, "val_cer": cer, "line_h": LINE_H}, open(CRNN_META_PATH, "w", encoding="utf-8"), ensure_ascii=False)
    return best


class CRNNPredictor:
    def __init__(self):
        from tensorflow import keras
        self.model = keras.models.load_model(CRNN_PATH)
        self.meta = json.load(open(CRNN_META_PATH, encoding="utf-8")); self.classes = self.meta["classes"]

    def read(self, line_img):
        g = cv2.cvtColor(line_img, cv2.COLOR_BGR2GRAY) if line_img.ndim == 3 else line_img
        s = LINE_H / g.shape[0]
        g = cv2.resize(g, (max(int(g.shape[1] * s), 16), LINE_H), interpolation=cv2.INTER_AREA)
        if g.shape[1] % 4: g = np.pad(g, ((0, 0), (0, 4 - g.shape[1] % 4)), mode="edge")
        lg = self.model.predict(norm_line(g)[None, ..., None], verbose=0)[0]
        ids, conf = greedy_decode(lg)
        return [self.classes[i] for i in ids], conf


def available():
    return os.path.exists(CRNN_PATH) and os.path.exists(CRNN_META_PATH)


if __name__ == "__main__":
    print("best val CER:", train())
