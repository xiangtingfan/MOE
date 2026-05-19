import argparse
import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils import ensure_dir


def load_summary(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({
                "target_subject": int(row["target_subject"]),
                "best_epoch": int(row["best_epoch"]),
                "best_acc": float(row["best_acc"]),
                "best_macro_f1": float(row["best_macro_f1"]),
                "best_kappa": float(row["best_kappa"]),
            })
    return sorted(rows, key=lambda x: x["target_subject"])


def plot_accuracy(rows, out_path):
    subjects = [row["target_subject"] for row in rows]
    acc = np.array([row["best_acc"] for row in rows], dtype=np.float64)
    mean_acc = float(acc.mean())

    colors = ["#4C78A8" if v < mean_acc else "#F58518" for v in acc]
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=180)
    bars = ax.bar([f"S{s:02d}" for s in subjects], acc, color=colors, width=0.72)
    ax.axhline(mean_acc, color="#333333", linestyle="--", linewidth=1.2, label=f"Mean Acc = {mean_acc:.4f}")
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Target Subject")
    ax.set_ylabel("Best Accuracy")
    ax.set_title("SEED-IV LOSO Accuracy by Target Subject")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", color="#DDDDDD", linewidth=0.8)
    ax.set_axisbelow(True)

    for bar, value in zip(bars, acc):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=0,
        )

    fig.tight_layout()
    ensure_dir(os.path.dirname(out_path))
    fig.savefig(out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    rows = load_summary(os.path.join(args.run_dir, "loso_summary.csv"))
    out_dir = args.output_dir or os.path.join(args.run_dir, "plots")
    ensure_dir(out_dir)
    plot_accuracy(rows, os.path.join(out_dir, "accuracy_by_subject.png"))

    best = max(rows, key=lambda x: x["best_acc"])
    print(f"saved: {out_dir}")
    print(f"mean_acc: {np.mean([r['best_acc'] for r in rows]):.4f}")
    print(f"best_target: {best['target_subject']:02d}, best_acc: {best['best_acc']:.4f}")


if __name__ == "__main__":
    main()
