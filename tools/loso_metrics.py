import argparse
import collections
import json
import math
from pathlib import Path


def _mean(values):
    values = list(values)
    if not values:
        return float("nan")
    return sum(values) / len(values)


def _std(values):
    values = list(values)
    if len(values) < 2:
        return float("nan")
    m = _mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def load_loso_summary(run_dir: Path):
    path = run_dir / "loso_summary.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected list in {path}, got {type(data)}")
    return data


def load_final_gaps_from_histories(run_dir: Path):
    gaps = []
    for history_path in sorted(run_dir.glob("target_*/*history.json")):
        history = json.loads(history_path.read_text(encoding="utf-8"))
        if not history:
            continue
        last = history[-1]
        train = last.get("train") or {}
        test = last.get("target_test") or {}
        if "acc" not in train or "acc" not in test or "loss" not in train or "loss" not in test:
            continue
        gaps.append(
            {
                "target_dir": history_path.parent.name,
                "final_train_acc": float(train["acc"]),
                "final_test_acc": float(test["acc"]),
                "final_acc_gap": float(train["acc"]) - float(test["acc"]),
                "final_train_loss": float(train["loss"]),
                "final_test_loss": float(test["loss"]),
                "final_loss_gap": float(test["loss"]) - float(train["loss"]),
            }
        )
    return gaps


def compute_metrics(run_dir: Path):
    loso = load_loso_summary(run_dir)
    best_acc = [float(x.get("best_acc")) for x in loso if x.get("best_acc") is not None]
    best_macro_f1 = [
        float(x.get("best_metrics", {}).get("macro_f1"))
        for x in loso
        if x.get("best_metrics", {}).get("macro_f1") is not None
    ]
    best_kappa = [
        float(x.get("best_metrics", {}).get("kappa"))
        for x in loso
        if x.get("best_metrics", {}).get("kappa") is not None
    ]

    best_epochs = [int(x.get("best_epoch")) for x in loso if x.get("best_epoch") is not None]
    best_epoch_counts = collections.Counter(best_epochs)

    final_gaps = load_final_gaps_from_histories(run_dir)
    final_acc_gaps = [g["final_acc_gap"] for g in final_gaps]
    final_loss_gaps = [g["final_loss_gap"] for g in final_gaps]

    return {
        "run_dir": str(run_dir),
        "n_targets": len(loso),
        "mean_best_acc": _mean(best_acc),
        "std_best_acc": _std(best_acc),
        "mean_best_macro_f1": _mean(best_macro_f1),
        "std_best_macro_f1": _std(best_macro_f1),
        "mean_best_kappa": _mean(best_kappa),
        "std_best_kappa": _std(best_kappa),
        "best_epoch_counts": dict(sorted(best_epoch_counts.items(), key=lambda kv: kv[0])),
        "mean_final_acc_gap": _mean(final_acc_gaps),
        "std_final_acc_gap": _std(final_acc_gaps),
        "mean_final_loss_gap": _mean(final_loss_gaps),
        "std_final_loss_gap": _std(final_loss_gaps),
        "targets_final_gaps": final_gaps,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    metrics = compute_metrics(args.run_dir)
    text = json.dumps(metrics, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
