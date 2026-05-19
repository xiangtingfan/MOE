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

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(1, ROOT_DIR)

from dataset import build_eeg_dataset, num_classes_for_dataset, resolve_window_stride  # noqa: E402
from model import SimpleTransformerMoE, SimpleTransformerMoEConfig  # noqa: E402
from utils import ensure_dir  # noqa: E402


def dict_to_namespace(d):
    return SimpleNamespace(**d)


def make_model(cfg, num_classes):
    model_cfg = SimpleTransformerMoEConfig(
        in_bands=5,
        num_channels=62,
        time_window=cfg.time_window,
        hidden_dim=cfg.hidden_dim,
        num_classes=num_classes,
        num_layers=cfg.num_layers,
        num_experts=cfg.num_experts,
        top_k=cfg.top_k,
        heads=cfg.heads,
        dropout=cfg.dropout,
        ffn_expansion=cfg.ffn_expansion,
        lambda_importance=cfg.lambda_importance,
        lambda_load=cfg.lambda_load,
        router_noise_std=cfg.router_noise_std,
        router_init_scale=cfg.router_init_scale,
        moe_residual_scale=cfg.moe_residual_scale,
        router_dim=getattr(cfg, "router_dim", 0),
        input_encoder=getattr(cfg, "input_encoder", "flat"),
    )
    return SimpleTransformerMoE(model_cfg)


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
    fig_w = max(7.0, matrix.shape[1] * 1.05)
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


def build_scope_subjects(cfg, target_subject, scope):
    all_subjects = list(range(cfg.num_subjects))
    source_subjects = [sid for sid in all_subjects if sid != target_subject]
    if scope == "source":
        return source_subjects
    if scope == "target":
        return [target_subject]
    if scope == "all":
        return all_subjects
    raise ValueError("scope must be source, target, or all")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--target_subject", type=int, required=True)
    parser.add_argument("--scope", choices=["source", "target", "all"], default="all")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    with open(os.path.join(args.run_dir, "config_used.json"), "r", encoding="utf-8") as f:
        cfg = dict_to_namespace(json.load(f))

    num_classes = num_classes_for_dataset(cfg.dataset_name)
    stride = resolve_window_stride(
        time_window=cfg.time_window,
        stride=getattr(cfg, "stride", None),
        overlap=getattr(cfg, "overlap", None),
    )
    subjects = build_scope_subjects(cfg, args.target_subject, args.scope)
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
    model = make_model(cfg, num_classes).to(device)
    ckpt_path = os.path.join(args.run_dir, f"target_{args.target_subject:02d}", "best.pt")
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    subject_counts = np.zeros((cfg.num_subjects, cfg.num_experts), dtype=np.int64)
    emotion_counts = np.zeros((num_classes, cfg.num_experts), dtype=np.int64)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    with torch.no_grad():
        for batch in loader:
            _, aux = model(batch["x"].to(device), return_aux=True)
            top1 = aux["topk_idx"][:, 0].detach().cpu().numpy()
            sids = batch["subject_id"].numpy()
            labels = batch["y"].numpy()
            for sid, label, expert in zip(sids, labels, top1):
                subject_counts[int(sid), int(expert)] += 1
                emotion_counts[int(label), int(expert)] += 1

    active_subjects = subjects
    subject_labels = [f"S{sid:02d}" for sid in active_subjects]
    subject_counts_active = subject_counts[active_subjects]
    subject_ratio = normalize_rows(subject_counts_active.astype(np.float64))
    emotion_ratio = normalize_rows(emotion_counts.astype(np.float64))
    emotion_labels = [f"label_{i}" for i in range(num_classes)]

    out_dir = args.output_dir or os.path.join(args.run_dir, "router_analysis", f"target_{args.target_subject:02d}_{args.scope}")
    ensure_dir(out_dir)

    save_csv(os.path.join(out_dir, "subject_expert_counts.csv"), subject_counts_active, "subject", subject_labels)
    save_csv(os.path.join(out_dir, "subject_expert_ratio.csv"), subject_ratio, "subject", subject_labels)
    save_csv(os.path.join(out_dir, "emotion_expert_counts.csv"), emotion_counts, "emotion", emotion_labels)
    save_csv(os.path.join(out_dir, "emotion_expert_ratio.csv"), emotion_ratio, "emotion", emotion_labels)

    title_prefix = f"{cfg.dataset_name.upper()} simple target {args.target_subject:02d} ({args.scope})"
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
    print(f"scope: {args.scope}")
    print(f"saved: {out_dir}")


if __name__ == "__main__":
    main()
