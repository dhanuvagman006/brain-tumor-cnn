"""
Data pipeline for the Brain Tumor MRI Dataset (Msoud Nickparvar, Kaggle).

  7,023 T1/T2/FLAIR MRI slices, 4 classes: glioma, meningioma, notumor, pituitary
  (merged from Figshare + SARTAJ + Br35H)

Steps (run once with `python src/data.py`):
  1. download  - via kagglehub (no API key needed for this public dataset)
  2. crop      - remove black background around the skull with OpenCV
  3. dedupe    - perceptual-hash duplicates are removed. The raw dataset has
                 images duplicated *between* Training and Testing; leaving them
                 in inflates test accuracy, so any training image that also
                 appears in the test set is dropped, as are images that appear
                 with two different labels.
  4. split     - stratified train / val split of the Training folder;
                 the official Testing folder is kept as the held-out test set
  5. manifest  - data/processed/manifest.csv + meta.json (mean/std, counts)

`make_dataset()` then builds the tf.data input pipeline with augmentation
implemented with raw TF image ops.
"""

import argparse
import hashlib
import json
import math
import os
import random
from collections import Counter, defaultdict

import cv2
import numpy as np
import tensorflow as tf

from model import CLASS_NAMES

KAGGLE_ID = "masoudnickparvar/brain-tumor-mri-dataset"
STORE_SIZE = 256          # images are stored at 256x256 after cropping


# --------------------------------------------------------------------------- #
# 1. Download
# --------------------------------------------------------------------------- #
def download():
    import kagglehub
    root = kagglehub.dataset_download(KAGGLE_ID)
    # find the folder that contains Training/ and Testing/
    for dirpath, dirnames, _ in os.walk(root):
        if "Training" in dirnames and "Testing" in dirnames:
            return dirpath
    raise FileNotFoundError(f"Training/Testing folders not found under {root}")


# --------------------------------------------------------------------------- #
# 2. Brain crop
# --------------------------------------------------------------------------- #
def crop_brain(gray, margin=4):
    """Crop to the largest bright contour (the head), dropping black borders."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 45, 255, cv2.THRESH_BINARY)
    th = cv2.erode(th, None, iterations=2)
    th = cv2.dilate(th, None, iterations=2)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    if w * h < 0.1 * gray.shape[0] * gray.shape[1]:   # implausibly small: keep all
        return gray
    H, W = gray.shape
    x0, y0 = max(0, x - margin), max(0, y - margin)
    x1, y1 = min(W, x + w + margin), min(H, y + h + margin)
    return gray[y0:y1, x0:x1]


def pad_to_square(img):
    h, w = img.shape
    s = max(h, w)
    out = np.zeros((s, s), dtype=img.dtype)
    out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return out


def dhash(gray, size=16):
    """Difference hash - robust to resizing / JPEG re-compression."""
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return hashlib.md5(np.packbits(bits).tobytes()).hexdigest()


# --------------------------------------------------------------------------- #
# 3-5. Prepare
# --------------------------------------------------------------------------- #
def prepare(raw_root, out_root="data/processed", val_frac=0.15, seed=42):
    random.seed(seed)
    records = []   # (split_src, label, src_path, hash, out_path)
    for split_src in ("Training", "Testing"):
        for label in CLASS_NAMES:
            d = os.path.join(raw_root, split_src, label)
            for fn in sorted(os.listdir(d)):
                src = os.path.join(d, fn)
                img = cv2.imread(src, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                img = pad_to_square(crop_brain(img))
                img = cv2.resize(img, (STORE_SIZE, STORE_SIZE),
                                 interpolation=cv2.INTER_AREA)
                h = dhash(img)
                out = os.path.join(out_root, "images", split_src.lower(), label,
                                   os.path.splitext(fn)[0] + ".png")
                os.makedirs(os.path.dirname(out), exist_ok=True)
                cv2.imwrite(out, img)
                records.append((split_src, label, out, h))

    # ---- dedupe ----
    labels_per_hash = defaultdict(set)
    for _, label, _, h in records:
        labels_per_hash[h].add(label)
    conflicting = {h for h, ls in labels_per_hash.items() if len(ls) > 1}
    test_hashes = {h for s, _, _, h in records if s == "Testing"}

    seen = set()
    train_pool, test = [], []
    stats = Counter()
    # Testing first so its copy of a duplicate is the one we keep.
    for split_src, label, path, h in sorted(records, key=lambda r: r[0] != "Testing"):
        if h in conflicting:
            stats["dropped_conflicting_label"] += 1
            continue
        if split_src == "Training" and h in test_hashes:
            stats["dropped_train_dup_of_test"] += 1
            continue
        if h in seen:
            stats[f"dropped_dup_within_{split_src.lower()}"] += 1
            continue
        seen.add(h)
        (test if split_src == "Testing" else train_pool).append((path, label))

    # ---- stratified train/val split ----
    by_cls = defaultdict(list)
    for p, l in train_pool:
        by_cls[l].append(p)
    train, val = [], []
    for l, paths in by_cls.items():
        random.shuffle(paths)
        n_val = int(round(len(paths) * val_frac))
        val += [(p, l) for p in paths[:n_val]]
        train += [(p, l) for p in paths[n_val:]]

    # ---- manifest ----
    with open(os.path.join(out_root, "manifest.csv"), "w") as f:
        f.write("path,label,split\n")
        for split, rows in (("train", train), ("val", val), ("test", test)):
            for p, l in rows:
                f.write(f"{os.path.abspath(p)},{l},{split}\n")

    # ---- normalisation stats from training images only ----
    s, s2, n = 0.0, 0.0, 0
    for p, _ in train:
        x = cv2.imread(p, cv2.IMREAD_GRAYSCALE).astype(np.float64) / 255.0
        s += x.sum(); s2 += (x ** 2).sum(); n += x.size
    mean = s / n
    std = math.sqrt(s2 / n - mean ** 2)

    meta = {
        "classes": CLASS_NAMES,
        "mean": mean, "std": std,
        "counts": {k: dict(Counter(l for _, l in rows))
                   for k, rows in (("train", train), ("val", val), ("test", test))},
        "dedupe": dict(stats),
    }
    with open(os.path.join(out_root, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


# --------------------------------------------------------------------------- #
# tf.data pipeline
# --------------------------------------------------------------------------- #
def read_manifest(out_root="data/processed"):
    rows = defaultdict(list)
    with open(os.path.join(out_root, "manifest.csv")) as f:
        next(f)
        for line in f:
            p, l, s = line.strip().rsplit(",", 2)
            rows[s].append((p, CLASS_NAMES.index(l)))
    with open(os.path.join(out_root, "meta.json")) as f:
        meta = json.load(f)
    return rows, meta


def _rotate(img, angle):
    """Rotate an HxWxC image about its centre with a projective transform."""
    h = tf.cast(tf.shape(img)[0], tf.float32)
    w = tf.cast(tf.shape(img)[1], tf.float32)
    c, s = tf.math.cos(angle), tf.math.sin(angle)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    # inverse mapping output -> input
    transform = [c, s, cx - c * cx - s * cy,
                 -s, c, cy + s * cx - c * cy, 0.0, 0.0]
    out = tf.raw_ops.ImageProjectiveTransformV3(
        images=img[None], transforms=tf.convert_to_tensor([transform]),
        output_shape=tf.shape(img)[:2], fill_value=0.0,
        interpolation="BILINEAR", fill_mode="CONSTANT")
    return out[0]


def augment(img, size):
    """img: STORE_SIZE x STORE_SIZE x 1 float in [0,1]."""
    # random resized crop (scale 70-100%, aspect 0.85-1.18)
    scale = tf.random.uniform([], 0.70, 1.0)
    ratio = tf.math.exp(tf.random.uniform([], math.log(0.85), math.log(1.18)))
    S = float(STORE_SIZE)
    ch = tf.cast(tf.clip_by_value(S * tf.sqrt(scale / ratio), 32, S), tf.int32)
    cw = tf.cast(tf.clip_by_value(S * tf.sqrt(scale * ratio), 32, S), tf.int32)
    img = tf.image.random_crop(img, [ch, cw, 1])
    img = tf.image.resize(img, [size, size], method="bilinear")

    img = tf.image.random_flip_left_right(img)
    img = _rotate(img, tf.random.uniform([], -15.0, 15.0) * math.pi / 180.0)

    # intensity: brightness, contrast, gamma
    img = img + tf.random.uniform([], -0.08, 0.08)
    mean = tf.math.reduce_mean(img)
    img = (img - mean) * tf.random.uniform([], 0.8, 1.25) + mean
    img = tf.clip_by_value(img, 0.0, 1.0)
    img = tf.math.pow(img + 1e-6, tf.random.uniform([], 0.8, 1.25))
    return tf.clip_by_value(img, 0.0, 1.0)


def make_dataset(rows, meta, size=224, batch=32, training=False, num_classes=4):
    paths = [p for p, _ in rows]
    labels = [l for _, l in rows]
    mean, std = meta["mean"], meta["std"]

    def load(path, label):
        img = tf.io.decode_png(tf.io.read_file(path), channels=1)
        img = tf.cast(img, tf.float32) / 255.0
        if training:
            img = augment(img, size)
        else:
            img = tf.image.resize(img, [size, size], method="bilinear")
        img = (img - mean) / std
        img.set_shape([size, size, 1])
        return img, tf.one_hot(label, num_classes)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), reshuffle_each_iteration=True)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if not training:
        ds = ds.cache()
    ds = ds.batch(batch, drop_remainder=training)
    return ds.prefetch(tf.data.AUTOTUNE)


def mixup_cutmix(x, y, alpha_mix=0.2, alpha_cut=1.0, p=0.5):
    """With probability p apply either MixUp or CutMix to a batch."""
    if tf.random.uniform([]) > p:
        return x, y
    b = tf.shape(x)[0]
    idx = tf.random.shuffle(tf.range(b))
    x2, y2 = tf.gather(x, idx), tf.gather(y, idx)

    def sample_beta(a):
        g1 = tf.random.gamma([], a)
        g2 = tf.random.gamma([], a)
        return g1 / (g1 + g2)

    if tf.random.uniform([]) < 0.5:   # MixUp
        lam = sample_beta(alpha_mix)
        return lam * x + (1 - lam) * x2, lam * y + (1 - lam) * y2

    # CutMix
    lam = sample_beta(alpha_cut)
    H, W = tf.shape(x)[1], tf.shape(x)[2]
    rh = tf.cast(tf.cast(H, tf.float32) * tf.sqrt(1 - lam), tf.int32)
    rw = tf.cast(tf.cast(W, tf.float32) * tf.sqrt(1 - lam), tf.int32)
    cy = tf.random.uniform([], 0, H, dtype=tf.int32)
    cx = tf.random.uniform([], 0, W, dtype=tf.int32)
    y0, y1 = tf.clip_by_value(cy - rh // 2, 0, H), tf.clip_by_value(cy + rh // 2, 0, H)
    x0, x1 = tf.clip_by_value(cx - rw // 2, 0, W), tf.clip_by_value(cx + rw // 2, 0, W)
    ys = tf.range(H)[:, None]
    xs = tf.range(W)[None, :]
    box = tf.cast((ys >= y0) & (ys < y1) & (xs >= x0) & (xs < x1), x.dtype)
    box = box[None, :, :, None]
    x = x * (1 - box) + x2 * box
    lam_adj = 1 - tf.cast((y1 - y0) * (x1 - x0), tf.float32) / tf.cast(H * W, tf.float32)
    return x, lam_adj * y + (1 - lam_adj) * y2


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None, help="path containing Training/ and Testing/ (downloads if omitted)")
    ap.add_argument("--out", default="data/processed")
    args = ap.parse_args()
    raw = args.raw or download()
    print("raw dataset:", raw)
    meta = prepare(raw, args.out)
    print(json.dumps(meta, indent=2))
