"""
Evaluate the best checkpoint on the held-out (deduplicated) test set.

    python src/evaluate.py --tta

Writes to outputs/:
  test_metrics.json, classification_report.txt,
  confusion_matrix.png, roc_curves.png, training_curves.png
"""

import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve)

from data import make_dataset, read_manifest
from model import CLASS_NAMES, NeuroResNet


def load_model(out_dir, cfg=None):
    cfg = cfg or json.load(open(os.path.join(out_dir, "train_config.json")))
    model = NeuroResNet(num_classes=len(CLASS_NAMES), dropout=cfg.get("dropout", 0.35),
                        drop_path=cfg.get("drop_path", 0.1))
    tf.train.Checkpoint(model=model).read(
        os.path.join(out_dir, "best", "ckpt")).expect_partial()
    return model, cfg


def predict_probs(model, ds, tta=False):
    @tf.function
    def fwd(x):
        p = tf.nn.softmax(model(x, training=False))
        if tta:   # horizontal flip + small zoom averaging
            p += tf.nn.softmax(model(tf.image.flip_left_right(x), training=False))
            s = tf.shape(x)[1]
            crop = tf.image.resize(tf.image.central_crop(x, 0.9), [s, s])
            p += tf.nn.softmax(model(crop, training=False))
            p /= 3.0
        return p

    ys, ps = [], []
    for x, y in ds:
        ps.append(fwd(x).numpy())
        ys.append(np.argmax(y.numpy(), 1))
    return np.concatenate(ys), np.concatenate(ps)


def plot_confusion(cm, path, title):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    norm = cm / cm.sum(1, keepdims=True)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.1%}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.6 else "black", fontsize=9)
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=30)
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_roc(y, p, path):
    fig, ax = plt.subplots(figsize=(6, 5))
    for k, name in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y == k, p[:, k])
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y == k, p[:, k]):.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (one-vs-rest)"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_history(hist_csv, path):
    if not os.path.exists(hist_csv):
        return
    rows = list(csv.DictReader(open(hist_csv)))
    ep = [int(r["epoch"]) for r in rows]
    f = lambda k: [float(r[k]) for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(ep, f("train_loss"), label="train"); a1.plot(ep, f("val_loss"), label="val (EMA)")
    a1.set_title("Loss"); a1.set_xlabel("epoch"); a1.legend()
    a2.plot(ep, f("train_acc"), label="train"); a2.plot(ep, f("val_acc"), label="val (EMA)")
    a2.set_title("Accuracy"); a2.set_xlabel("epoch"); a2.legend()
    a2.set_ylim(min(0.8, min(f("val_acc"))), 1.0)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--model_dir", default=None,
                    help="folder with best/ckpt + train_config.json (default: --out)")
    ap.add_argument("--out", default="outputs", help="where reports and plots are written")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--tta", action="store_true")
    args = ap.parse_args()
    args.model_dir = args.model_dir or args.out
    os.makedirs(args.out, exist_ok=True)

    rows, meta = read_manifest(args.data)
    model, cfg = load_model(args.model_dir)
    ds = make_dataset(rows[args.split], meta, cfg.get("size", 224), 32)

    results = {}
    for use_tta in ([False, True] if args.tta else [False]):
        y, p = predict_probs(model, ds, tta=use_tta)
        pred = p.argmax(1)
        tag = "tta" if use_tta else "plain"
        results[tag] = {
            "accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro"),
            "cohen_kappa": cohen_kappa_score(y, pred),
            "macro_auc": roc_auc_score(y, p, multi_class="ovr"),
            "n": int(len(y)),
            "errors": int((pred != y).sum()),
        }
        report = classification_report(y, pred, target_names=CLASS_NAMES, digits=4)
        print(f"\n=== {args.split} set ({tag}) ===\n{report}")
        print(json.dumps(results[tag], indent=2))
        with open(os.path.join(args.out, f"classification_report_{tag}.txt"), "w") as f:
            f.write(report)
        cm = confusion_matrix(y, pred)
        plot_confusion(cm, os.path.join(args.out, f"confusion_matrix_{tag}.png"),
                       f"{args.split} set - acc {results[tag]['accuracy']:.2%} ({tag})")
        plot_roc(y, p, os.path.join(args.out, f"roc_curves_{tag}.png"))

    plot_history(os.path.join(args.model_dir, "history.csv"),
                 os.path.join(args.out, "training_curves.png"))
    with open(os.path.join(args.out, f"{args.split}_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
