import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from utils import ensure_dir


def plot_confusion(cm, labels, title, out_path):
    cm = np.asarray(cm, dtype=np.int64)
    row_sum = cm.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1
    cm_norm = cm / row_sum

    fig, ax = plt.subplots(figsize=(5.8, 5.0), dpi=180)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_title(title)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm_norm[i, j]
            color = "white" if value > 0.55 else "#222222"
            ax.text(j, i, f"{cm[i, j]}\n{value:.2f}", ha="center", va="center", color=color, fontsize=9)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalized ratio")
    fig.tight_layout()
    ensure_dir(os.path.dirname(out_path))
    fig.savefig(out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--target_subject", type=int, required=True)
    parser.add_argument("--output_dir", default=None)
    args = parser.parse_args()

    target_dir = os.path.join(args.run_dir, f"target_{args.target_subject:02d}")
    with open(os.path.join(target_dir, "summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    cm = summary["best_metrics"]["confusion_matrix"]
    labels = [f"label_{i}" for i in range(len(cm))]
    out_dir = args.output_dir or os.path.join(args.run_dir, "plots", f"target_{args.target_subject:02d}_confusion")
    out_path = os.path.join(out_dir, "confusion_matrix.png")
    title = (
        f"Target S{args.target_subject:02d} Confusion Matrix "
        f"(Acc={summary['best_acc']:.4f}, Epoch={summary['best_epoch']})"
    )
    plot_confusion(cm, labels, title, out_path)
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
