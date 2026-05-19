import argparse
import csv
import json
import os
import sys
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset import build_eeg_dataset, num_classes_for_dataset, resolve_window_stride
from model import EEGGMoEConfig, EEGSampleGMoE
from utils import ensure_dir


def dict_to_namespace(d):
    return SimpleNamespace(**d)


def make_model_from_run_config(cfg, num_classes):
    model_cfg = EEGGMoEConfig(
        in_bands=5,
        num_channels=62,
        time_window=cfg.time_window,
        hidden_dim=cfg.hidden_dim,
        num_classes=num_classes,
        num_layers=cfg.num_layers,
        num_experts=cfg.num_experts,
        top_k=cfg.top_k,
        heads=cfg.heads,
        dim_head=cfg.dim_head,
        dropout=cfg.dropout,
        pool=getattr(cfg, "pool", "cls"),
        lambda_importance=cfg.lambda_importance,
        lambda_load=cfg.lambda_load,
        router_noise_std=cfg.router_noise_std,
        router_init_scale=cfg.router_init_scale,
        moe_expert_type=getattr(cfg, "moe_expert_type", "graph") or "graph",
        moe_layer_scope=getattr(cfg, "moe_layer_scope", "final") or "final",
        ffn_expansion=getattr(cfg, "ffn_expansion", 2),
        ffn_hidden_dim=getattr(cfg, "ffn_hidden_dim", 128),
        moe_residual_scale=getattr(cfg, "moe_residual_scale", 1.0),
        classifier_type=getattr(cfg, "classifier_type", "linear") or "linear",
        classifier_hidden_dim=getattr(cfg, "classifier_hidden_dim", 128),
    )
    return EEGSampleGMoE(model_cfg)


def normalize_rows(counts):
    denom = counts.sum(axis=1, keepdims=True)
    denom[denom == 0] = 1
    return counts / denom


def save_csv(path, matrix, row_name, row_labels):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([row_name] + [f"expert_{i}" for i in range(matrix.shape[1])])
        for label, row in zip(row_labels, matrix):
            writer.writerow([label] + [float(v) for v in row])


def plot_heatmap(path, matrix, row_labels, title, ylabel):
    ensure_dir(os.path.dirname(path))
    fig_w = max(6.0, matrix.shape[1] * 1.1)
    fig_h = max(3.0, matrix.shape[0] * 0.35)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=180)
    im = ax.imshow(matrix, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("Expert")
    ax.set_ylabel(ylabel)
    ax.set_xticks(np.arange(matrix.shape[1]))
    ax.set_xticklabels([f"E{i}" for i in range(matrix.shape[1])])
    ax.set_yticks(np.arange(matrix.shape[0]))
    ax.set_yticklabels(row_labels)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color="white", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="Top-1 route ratio")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--target_subject", type=int, required=True)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    with open(os.path.join(args.run_dir, "config_used.json"), "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)
    cfg = dict_to_namespace(cfg_dict)
    num_classes = num_classes_for_dataset(cfg.dataset_name)

    stride = resolve_window_stride(
        time_window=cfg.time_window,
        stride=getattr(cfg, "stride", None),
        overlap=getattr(cfg, "overlap", None),
    )
    subjects = list(range(cfg.num_subjects))
    dataset = build_eeg_dataset(
        cfg.dataset_name,
        cfg.data_path,
        cfg.session,
        subjects,
        cfg.time_window,
        stride,
        normalization=getattr(cfg, "normalization", "subject_minmax"),
        norm_clip=getattr(cfg, "norm_clip", None),
        use_ea=getattr(cfg, "use_ea", False),
        ea_mode=getattr(cfg, "ea_mode", "mean_band"),
        ea_eps=getattr(cfg, "ea_eps", 1e-5),
    )

    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    model = make_model_from_run_config(cfg, num_classes).to(device)
    ckpt_path = os.path.join(args.run_dir, f"target_{args.target_subject:02d}", "best.pt")
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    subject_counts = np.zeros((cfg.num_subjects, cfg.num_experts), dtype=np.int64)
    emotion_counts = np.zeros((num_classes, cfg.num_experts), dtype=np.int64)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            _, aux = model(x, return_aux=True)
            top1 = aux["topk_idx"][:, 0].detach().cpu().numpy()
            sids = batch["subject_id"].numpy()
            labels = batch["y"].numpy()
            for sid, label, expert in zip(sids, labels, top1):
                subject_counts[int(sid), int(expert)] += 1
                emotion_counts[int(label), int(expert)] += 1

    subject_ratio = normalize_rows(subject_counts.astype(np.float64))
    emotion_ratio = normalize_rows(emotion_counts.astype(np.float64))

    out_dir = args.output_dir or os.path.join(args.run_dir, "router_analysis", f"target_{args.target_subject:02d}")
    ensure_dir(out_dir)

    subject_labels = [f"S{i:02d}" for i in range(cfg.num_subjects)]
    emotion_labels = [f"label_{i}" for i in range(num_classes)]
    save_csv(os.path.join(out_dir, "subject_expert_counts.csv"), subject_counts, "subject", subject_labels)
    save_csv(os.path.join(out_dir, "subject_expert_ratio.csv"), subject_ratio, "subject", subject_labels)
    save_csv(os.path.join(out_dir, "emotion_expert_counts.csv"), emotion_counts, "emotion", emotion_labels)
    save_csv(os.path.join(out_dir, "emotion_expert_ratio.csv"), emotion_ratio, "emotion", emotion_labels)

    title_prefix = f"{cfg.dataset_name.upper()} reg4 target {args.target_subject:02d}"
    plot_heatmap(
        os.path.join(out_dir, "subject_expert_ratio.png"),
        subject_ratio,
        subject_labels,
        f"{title_prefix}: subject -> top-1 expert",
        "Subject",
    )
    plot_heatmap(
        os.path.join(out_dir, "emotion_expert_ratio.png"),
        emotion_ratio,
        emotion_labels,
        f"{title_prefix}: emotion -> top-1 expert",
        "Emotion label",
    )

    print(f"checkpoint: {ckpt_path}")
    print(f"best_acc: {checkpoint['metrics']['acc']:.4f}")
    print(f"saved: {out_dir}")


if __name__ == "__main__":
    main()
