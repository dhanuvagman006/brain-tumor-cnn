"""
Predict the tumour class of MRI image(s) and visualise *why* with Grad-CAM.

    python src/predict.py path/to/scan.jpg [more.jpg ...] --out outputs/predictions
    python src/predict.py --gallery 16          # Grad-CAM grid of random test images

Grad-CAM (Selvaraju et al., 2017) is implemented by hand: gradients of the
class score w.r.t. the final feature map are global-averaged into channel
weights, and the weighted sum of feature maps gives the heat-map.
"""

import argparse
import json
import os
import random

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from data import STORE_SIZE, crop_brain, pad_to_square, read_manifest
from evaluate import load_model
from model import CLASS_NAMES


def preprocess(path, cfg):
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)
    gray = pad_to_square(crop_brain(gray))
    gray = cv2.resize(gray, (STORE_SIZE, STORE_SIZE), interpolation=cv2.INTER_AREA)
    size = cfg.get("size", 224)
    img = cv2.resize(gray, (size, size), interpolation=cv2.INTER_LINEAR)
    x = (img.astype(np.float32) / 255.0 - cfg["mean"]) / cfg["std"]
    return img, x[None, :, :, None]


def grad_cam(model, x, class_idx=None):
    x = tf.convert_to_tensor(x)
    with tf.GradientTape() as tape:
        fmap = model.features(x, training=False)
        tape.watch(fmap)
        logits = model.classify(fmap, training=False)
        probs = tf.nn.softmax(logits)[0]
        if class_idx is None:
            class_idx = int(tf.argmax(probs))
        score = logits[0, class_idx]
    grads = tape.gradient(score, fmap)[0]          # h x w x c
    weights = tf.reduce_mean(grads, axis=(0, 1))   # c
    cam = tf.nn.relu(tf.reduce_sum(fmap[0] * weights, axis=-1)).numpy()
    cam = cam / (cam.max() + 1e-8)
    return cam, probs.numpy(), class_idx


def overlay(gray, cam):
    cam = cv2.resize(cam, gray.shape[::-1], interpolation=cv2.INTER_CUBIC)
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[:, :, ::-1]
    base = np.stack([gray] * 3, -1)
    return np.uint8(0.6 * base + 0.4 * heat)


def run_single(model, cfg, path, out_dir):
    gray, x = preprocess(path, cfg)
    cam, probs, k = grad_cam(model, x)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(gray, cmap="gray"); axes[0].set_title("Input (brain-cropped)")
    axes[1].imshow(overlay(gray, cam)); axes[1].set_title(f"Grad-CAM: {CLASS_NAMES[k]}")
    axes[2].barh(CLASS_NAMES, probs, color=["C3" if i == k else "C0" for i in range(4)])
    axes[2].set_xlim(0, 1); axes[2].set_title("Class probability")
    for a in axes[:2]:
        a.axis("off")
    fig.tight_layout()
    out = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + "_pred.png")
    fig.savefig(out, dpi=130); plt.close(fig)
    result = {"image": path, "prediction": CLASS_NAMES[k],
              "confidence": float(probs[k]),
              "probabilities": {c: float(p) for c, p in zip(CLASS_NAMES, probs)},
              "visualisation": out}
    print(json.dumps(result, indent=2))
    return result


def run_gallery(model, cfg, data_dir, n, out_dir, seed=0):
    rows, _ = read_manifest(data_dir)
    random.seed(seed)
    picks = random.sample(rows["test"], n)
    cols = 4
    fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(3.2 * cols, 3.4 * np.ceil(n / cols)))
    for ax, (path, label) in zip(axes.flat, picks):
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)   # already cropped
        size = cfg.get("size", 224)
        g = cv2.resize(gray, (size, size))
        x = ((g.astype(np.float32) / 255.0 - cfg["mean"]) / cfg["std"])[None, :, :, None]
        cam, probs, k = grad_cam(model, x)
        ax.imshow(overlay(g, cam)); ax.axis("off")
        ok = k == label
        ax.set_title(f"true: {CLASS_NAMES[label]}\npred: {CLASS_NAMES[k]} ({probs[k]:.1%})",
                     color="green" if ok else "red", fontsize=9)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    out = os.path.join(out_dir, "gradcam_gallery.png")
    fig.savefig(out, dpi=130); plt.close(fig)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*")
    ap.add_argument("--model_dir", default="outputs")
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="outputs/predictions")
    ap.add_argument("--gallery", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model, cfg = load_model(args.model_dir)
    for p in args.images:
        run_single(model, cfg, p, args.out)
    if args.gallery:
        run_gallery(model, cfg, args.data, args.gallery, args.out)


if __name__ == "__main__":
    main()
