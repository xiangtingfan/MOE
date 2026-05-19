import argparse
import csv
import os
import sys
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(1, ROOT_DIR)

from dataset import (  # noqa: E402
    SubjectClassBalancedBatchSampler,
    build_datasets_for_loso,
    num_classes_for_dataset,
)
from train import evaluate, train_one_epoch  # noqa: E402
from utils import ensure_dir, load_yaml_or_json, save_json, set_seed  # noqa: E402
from model import SimpleTransformerMoE, SimpleTransformerMoEConfig  # noqa: E402


def dict_to_namespace(d):
    return SimpleNamespace(**d)


def make_loaders(args, source_dataset, target_dataset, num_classes):
    if getattr(args, "use_balanced_sampler", True):
        sampler = SubjectClassBalancedBatchSampler(
            source_dataset,
            subjects_per_batch=args.subjects_per_batch,
            samples_per_class=args.samples_per_class,
            num_classes=num_classes,
            batches_per_epoch=args.batches_per_epoch,
        )
        train_loader = DataLoader(source_dataset, batch_sampler=sampler, num_workers=args.num_workers, pin_memory=True)
    else:
        train_loader = DataLoader(
            source_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=args.num_workers,
            pin_memory=True,
        )

    test_loader = DataLoader(
        target_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader


def make_model(args, num_classes):
    cfg = SimpleTransformerMoEConfig(
        in_bands=5,
        num_channels=62,
        time_window=args.time_window,
        hidden_dim=args.hidden_dim,
        num_classes=num_classes,
        num_layers=args.num_layers,
        num_experts=args.num_experts,
        top_k=args.top_k,
        heads=args.heads,
        dropout=args.dropout,
        ffn_expansion=args.ffn_expansion,
        lambda_importance=args.lambda_importance,
        lambda_load=args.lambda_load,
        router_noise_std=args.router_noise_std,
        router_init_scale=args.router_init_scale,
        moe_residual_scale=args.moe_residual_scale,
        router_dim=getattr(args, "router_dim", 0),
        input_encoder=getattr(args, "input_encoder", "flat"),
    )
    return SimpleTransformerMoE(cfg), cfg


def count_model_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"total": total, "trainable": trainable}


def save_history_csv(history, path):
    ensure_dir(os.path.dirname(path))
    fieldnames = [
        "epoch",
        "lr",
        "train_loss",
        "train_loss_cls",
        "train_loss_aux",
        "train_loss_coral",
        "train_acc",
        "target_loss",
        "target_loss_aux",
        "target_acc",
        "target_macro_f1",
        "target_kappa",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in history:
            train = item["train"]
            target = item["target_test"]
            writer.writerow({
                "epoch": item["epoch"],
                "lr": item["lr"],
                "train_loss": train["loss"],
                "train_loss_cls": train["loss_cls"],
                "train_loss_aux": train["loss_aux"],
                "train_loss_coral": train.get("loss_coral", 0.0),
                "train_acc": train["acc"],
                "target_loss": target["loss"],
                "target_loss_aux": target["loss_aux"],
                "target_acc": target["acc"],
                "target_macro_f1": target["macro_f1"],
                "target_kappa": target["kappa"],
            })


def save_accuracy_report(history, best_state, path):
    report = {
        "best_epoch": best_state["epoch"] if best_state else None,
        "best_acc": best_state["metrics"]["acc"] if best_state else None,
        "best_macro_f1": best_state["metrics"]["macro_f1"] if best_state else None,
        "best_per_class_f1": best_state["metrics"].get("per_class_f1") if best_state else None,
        "best_kappa": best_state["metrics"]["kappa"] if best_state else None,
        "epochs": [
            {
                "epoch": item["epoch"],
                "train_acc": item["train"]["acc"],
                "target_acc": item["target_test"]["acc"],
                "target_macro_f1": item["target_test"]["macro_f1"],
                "target_per_class_f1": item["target_test"].get("per_class_f1"),
                "target_kappa": item["target_test"]["kappa"],
            }
            for item in history
        ],
    }
    save_json(report, path)


def save_loso_summary_csv(summaries, path):
    ensure_dir(os.path.dirname(path))
    fieldnames = ["target_subject", "best_epoch", "best_acc", "best_macro_f1", "best_kappa"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in summaries:
            metrics = item.get("best_metrics") or {}
            writer.writerow({
                "target_subject": item["target_subject"],
                "best_epoch": item["best_epoch"],
                "best_acc": item["best_acc"],
                "best_macro_f1": metrics.get("macro_f1"),
                "best_kappa": metrics.get("kappa"),
            })


def run_one_target(args, target_subject: int):
    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    num_classes = num_classes_for_dataset(args.dataset_name)
    source_dataset, target_dataset, source_subjects = build_datasets_for_loso(args, target_subject)
    train_loader, test_loader = make_loaders(args, source_dataset, target_dataset, num_classes)

    model, model_cfg = make_model(args, num_classes)
    model.to(device)
    out_dir = os.path.join(args.output_dir, f"target_{target_subject:02d}")
    ensure_dir(out_dir)
    save_json({"model_cfg": model_cfg, "parameters": count_model_parameters(model)}, os.path.join(out_dir, "model_info.json"))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history = []
    best_acc = -1.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        train_log = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            grad_clip=args.grad_clip,
            lambda_coral=getattr(args, "lambda_coral", 0.0),
        )
        test_log = evaluate(model, test_loader, device, num_classes)
        scheduler.step()
        row = {"epoch": epoch, "train": train_log, "target_test": test_log, "lr": scheduler.get_last_lr()[0]}
        history.append(row)
        print(
            f"[target {target_subject:02d}] epoch {epoch:03d} | "
            f"train_loss={train_log['loss']:.4f} train_acc={train_log['acc']:.4f} | "
            f"test_acc={test_log['acc']:.4f} f1={test_log['macro_f1']:.4f} kappa={test_log['kappa']:.4f} | "
            f"load={train_log['last_load']}"
        )

        if test_log["acc"] > best_acc:
            best_acc = test_log["acc"]
            best_state = {
                "model": model.state_dict(),
                "model_cfg": model_cfg,
                "args": vars(args),
                "epoch": epoch,
                "metrics": test_log,
                "source_subjects": source_subjects,
                "target_subject": target_subject,
            }
            torch.save(best_state, os.path.join(out_dir, "best.pt"))
            torch.save(model.state_dict(), os.path.join(out_dir, "best_model_params.pt"))

        save_json(history, os.path.join(out_dir, "history.json"))
        save_history_csv(history, os.path.join(out_dir, "history.csv"))
        save_accuracy_report(history, best_state, os.path.join(out_dir, "accuracy.json"))

    torch.save(model.state_dict(), os.path.join(out_dir, "last_model_params.pt"))
    summary = {
        "target_subject": target_subject,
        "source_subjects": source_subjects,
        "best_acc": best_acc,
        "best_epoch": best_state["epoch"] if best_state else None,
        "best_metrics": best_state["metrics"] if best_state else None,
    }
    save_json(summary, os.path.join(out_dir, "summary.json"))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--target_subject", type=int, default=-1, help="-1 means run all LOSO targets")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batches_per_epoch", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--router_dim", type=int, default=None)
    parser.add_argument("--moe_residual_scale", type=float, default=None)
    parser.add_argument("--input_encoder", choices=["flat", "spatial_squeeze"], default=None)
    cli = parser.parse_args()

    cfg = load_yaml_or_json(cli.config)
    for key in (
        "output_dir",
        "hidden_dim",
        "epochs",
        "batches_per_epoch",
        "dropout",
        "router_dim",
        "moe_residual_scale",
        "input_encoder",
    ):
        value = getattr(cli, key)
        if value is not None:
            cfg[key] = value
    args = dict_to_namespace(cfg)
    args.config = cli.config
    set_seed(args.seed)
    ensure_dir(args.output_dir)
    save_json(cfg, os.path.join(args.output_dir, "config_used.json"))

    targets = [cli.target_subject] if cli.target_subject >= 0 else list(range(args.num_subjects))
    summaries = [run_one_target(args, target) for target in targets]
    save_json(summaries, os.path.join(args.output_dir, "loso_summary.json"))
    save_loso_summary_csv(summaries, os.path.join(args.output_dir, "loso_summary.csv"))


if __name__ == "__main__":
    main()
