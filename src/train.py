"""
Custom training loop (tf.GradientTape) for NeuroResNet.

    python src/train.py --epochs 60 --batch 32

Features: AdamW (hand-written) + warm-up/cosine LR, label smoothing,
MixUp/CutMix, stochastic depth, EMA weights, gradient clipping,
best-checkpoint selection on validation accuracy, CSV history.
"""

import argparse
import csv
import json
import os
import time

import numpy as np
import tensorflow as tf

from data import make_dataset, mixup_cutmix, read_manifest
from model import CLASS_NAMES, NeuroResNet, count_params
from optim import EMA, AdamW, WarmupCosine, cross_entropy


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=3, help="warm-up epochs")
    ap.add_argument("--smoothing", type=float, default=0.1)
    ap.add_argument("--mix_prob", type=float, default=0.3)
    ap.add_argument("--mix_off_frac", type=float, default=0.15,
                    help="turn MixUp/CutMix off for the last fraction of epochs")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--dropout", type=float, default=0.35)
    ap.add_argument("--drop_path", type=float, default=0.1)
    ap.add_argument("--xla", action="store_true", help="XLA-compile the train step")
    ap.add_argument("--limit", type=int, default=0, help="debug: use N samples per split")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def evaluate_logits(predict_fn, ds):
    ys, ps = [], []
    for x, y in ds:
        ps.append(predict_fn(x).numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main():
    args = parse_args()
    tf.random.set_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    rows, meta = read_manifest(args.data)
    if args.limit:
        rows = {k: v[:: max(1, len(v) // args.limit)][: args.limit] for k, v in rows.items()}
    print({k: len(v) for k, v in rows.items()}, "| dedupe:", meta.get("dedupe"))

    train_ds = make_dataset(rows["train"], meta, args.size, args.batch, training=True)
    val_ds = make_dataset(rows["val"], meta, args.size, args.batch)

    model = NeuroResNet(num_classes=len(CLASS_NAMES), dropout=args.dropout,
                        drop_path=args.drop_path)
    model(tf.zeros([1, args.size, args.size, 1]))   # sanity forward pass
    print(f"NeuroResNet trainable parameters: {count_params(model):,}")

    steps_per_epoch = len(rows["train"]) // args.batch
    total_steps = steps_per_epoch * args.epochs
    schedule = WarmupCosine(args.lr, total_steps, steps_per_epoch * args.warmup)
    opt = AdamW(model.trainable_variables, schedule, weight_decay=args.wd)
    ema = EMA(model.variables, decay=args.ema)   # includes BN running stats

    def train_step_impl(x, y):
        with tf.GradientTape() as tape:
            logits = model(x, training=True)
            loss = cross_entropy(y, logits, args.smoothing)
        grads = tape.gradient(loss, model.trainable_variables)
        lr = opt.apply(grads)
        # EMA warm-up: average fast at the start, slowly later
        t = tf.cast(opt.step, tf.float32)
        ema.update(tf.minimum(args.ema, (1.0 + t) / (10.0 + t)))
        acc = tf.reduce_mean(tf.cast(
            tf.argmax(logits, -1) == tf.argmax(y, -1), tf.float32))
        return loss, acc, lr

    train_step = tf.function(train_step_impl, jit_compile=args.xla)

    @tf.function
    def predict(x):
        return model(x, training=False)

    ckpt = tf.train.Checkpoint(model=model)
    best_path = os.path.join(args.out, "best", "ckpt")
    hist_path = os.path.join(args.out, "history.csv")
    with open(hist_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "lr", "train_loss", "train_acc",
                                "val_loss", "val_acc", "time_s"])

    best_acc, best_loss, best_epoch = -1.0, 1e9, -1
    mix_until = int(args.epochs * (1 - args.mix_off_frac))

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        losses, accs = [], []
        use_mix = args.mix_prob > 0 and epoch <= mix_until
        for step, (x, y) in enumerate(train_ds):
            if use_mix:
                x, y = mixup_cutmix(x, y, p=args.mix_prob)
            loss, acc, lr = train_step(x, y)
            losses.append(float(loss)); accs.append(float(acc))
            if step % 50 == 0:
                print(f"  ep {epoch:3d} step {step:4d}/{steps_per_epoch} "
                      f"loss {np.mean(losses):.4f} acc {np.mean(accs):.4f} lr {float(lr):.2e}",
                      flush=True)

        # ---- validate with EMA weights ----
        ema.swap_in()
        y_val, logits = evaluate_logits(predict, val_ds)
        val_loss = float(cross_entropy(tf.constant(y_val), tf.constant(logits)))
        val_acc = float(np.mean(np.argmax(logits, 1) == np.argmax(y_val, 1)))
        improved = val_acc > best_acc or (val_acc == best_acc and val_loss < best_loss)
        if improved:
            best_acc, best_loss, best_epoch = val_acc, val_loss, epoch
            ckpt.write(best_path)
        ema.swap_out()

        dt = time.time() - t0
        print(f"epoch {epoch:3d}/{args.epochs} | train loss {np.mean(losses):.4f} "
              f"acc {np.mean(accs):.4f} | val loss {val_loss:.4f} acc {val_acc:.4f} "
              f"| {dt:.0f}s {'*best*' if improved else ''}", flush=True)
        with open(hist_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, float(lr), np.mean(losses), np.mean(accs),
                                    val_loss, val_acc, round(dt, 1)])

    print(f"\nBest val acc {best_acc:.4f} (loss {best_loss:.4f}) at epoch {best_epoch}")
    ckpt.read(best_path).expect_partial()

    # Export a self-contained SavedModel for deployment
    export_dir = os.path.join(args.out, "saved_model")
    tf.saved_model.save(model, export_dir, signatures={"serving_default": model.serve})
    with open(os.path.join(args.out, "train_config.json"), "w") as f:
        json.dump({**vars(args), "best_val_acc": best_acc, "best_epoch": best_epoch,
                   "params": count_params(model), "mean": meta["mean"],
                   "std": meta["std"], "classes": CLASS_NAMES}, f, indent=2)
    print("saved:", best_path, "and", export_dir)


if __name__ == "__main__":
    main()
