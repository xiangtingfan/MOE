import argparse
import csv
import json
import os
import sys

import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils import ensure_dir


def load_history(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({
                "epoch": int(row["epoch"]),
                "train_loss": float(row["train_loss"]),
                "train_loss_cls": float(row["train_loss_cls"]),
                "train_loss_aux": float(row["train_loss_aux"]),
                "train_acc": float(row["train_acc"]),
                "target_loss": float(row["target_loss"]),
                "target_loss_aux": float(row["target_loss_aux"]),
                "target_acc": float(row["target_acc"]),
                "target_macro_f1": float(row["target_macro_f1"]),
                "target_kappa": float(row["target_kappa"]),
            })
    return rows


def load_summary(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_loss(rows, best_epoch, out_path):
    epochs = [row["epoch"] for row in rows]
    train_loss = [row["train_loss"] for row in rows]
    target_loss = [row["target_loss"] for row in rows]
    train_cls = [row["train_loss_cls"] for row in rows]

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=180)
    ax.plot(epochs, train_loss, label="Source train loss", color="#4C78A8", linewidth=2.0)
    ax.plot(epochs, train_cls, label="Source CE loss", color="#72B7B2", linewidth=1.6, linestyle=":")
    ax.plot(epochs, target_loss, label="Target test loss", color="#F58518", linewidth=2.0)
    ax.axvline(best_epoch, color="#333333", linestyle="--", linewidth=1.0, label=f"Best epoch {best_epoch}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Target S00: Source vs Target Loss")
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.tight_layout()
    ensure_dir(os.path.dirname(out_path))
    fig.savefig(out_path)
    plt.close(fig)


def plot_acc(rows, best_epoch, out_path):
    epochs = [row["epoch"] for row in rows]
    train_acc = [row["train_acc"] for row in rows]
    target_acc = [row["target_acc"] for row in rows]
    target_f1 = [row["target_macro_f1"] for row in rows]

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=180)
    ax.plot(epochs, train_acc, label="Source train acc", color="#4C78A8", linewidth=2.0)
    ax.plot(epochs, target_acc, label="Target test acc", color="#F58518", linewidth=2.0)
    ax.plot(epochs, target_f1, label="Target macro-F1", color="#54A24B", linewidth=1.7, linestyle=":")
    ax.axvline(best_epoch, color="#333333", linestyle="--", linewidth=1.0, label=f"Best epoch {best_epoch}")
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_title("Target S00: Source vs Target Accuracy")
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.tight_layout()
    ensure_dir(os.path.dirname(out_path))
    fig.savefig(out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--target_subject", type=int, default=0)
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    target_dir = os.path.join(args.run_dir, f"target_{args.target_subject:02d}")
    rows = load_history(os.path.join(target_dir, "history.csv"))
    summary = load_summary(os.path.join(target_dir, "summary.json"))
    out_dir = args.output_dir or os.path.join(args.run_dir, "plots", f"target_{args.target_subject:02d}_history")
    ensure_dir(out_dir)

    plot_loss(rows, summary["best_epoch"], os.path.join(out_dir, "loss_curve.png"))
    plot_acc(rows, summary["best_epoch"], os.path.join(out_dir, "accuracy_curve.png"))
    print(f"saved: {out_dir}")
    print(f"best_epoch: {summary['best_epoch']}, best_acc: {summary['best_acc']:.4f}")


if __name__ == "__main__":
    main()
