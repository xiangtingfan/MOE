import argparse
import json
import math
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _mean(xs: List[float]) -> float:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float("nan") if not xs else sum(xs) / len(xs)


def _safe_get(d: Dict[str, Any], *keys: str) -> Optional[float]:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    if isinstance(cur, (int, float)):
        return float(cur)
    return None


@dataclass
class TargetMetrics:
    target: str
    best_epoch: int
    best_acc: float
    best_macro_f1: float
    best_kappa: float
    final_train_acc: float
    final_test_acc: float
    final_train_loss: float
    final_test_loss: float

    @property
    def final_acc_gap(self) -> float:
        return self.final_train_acc - self.final_test_acc

    @property
    def final_loss_gap(self) -> float:
        return self.final_test_loss - self.final_train_loss


def _load_history(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Unexpected history format in {path}")
    return data


def _summarize_target(history_path: Path) -> TargetMetrics:
    history = _load_history(history_path)
    if not history:
        raise ValueError(f"Empty history: {history_path}")

    best_idx = None
    best_acc = -1.0
    for idx, row in enumerate(history):
        acc = _safe_get(row, "target_test", "acc")
        if acc is None:
            continue
        if acc > best_acc:
            best_acc = acc
            best_idx = idx

    if best_idx is None:
        raise ValueError(f"No target_test.acc in: {history_path}")

    best_row = history[best_idx]
    best_epoch = int(best_row.get("epoch", best_idx + 1))
    best_macro_f1 = _safe_get(best_row, "target_test", "macro_f1")
    best_kappa = _safe_get(best_row, "target_test", "kappa")

    last = history[-1]
    final_train_acc = _safe_get(last, "train", "acc")
    final_test_acc = _safe_get(last, "target_test", "acc")
    final_train_loss = _safe_get(last, "train", "loss")
    final_test_loss = _safe_get(last, "target_test", "loss")

    missing = [
        ("best_macro_f1", best_macro_f1),
        ("best_kappa", best_kappa),
        ("final_train_acc", final_train_acc),
        ("final_test_acc", final_test_acc),
        ("final_train_loss", final_train_loss),
        ("final_test_loss", final_test_loss),
    ]
    for name, val in missing:
        if val is None:
            raise ValueError(f"Missing {name} in {history_path}")

    return TargetMetrics(
        target=history_path.parent.name,
        best_epoch=best_epoch,
        best_acc=float(best_acc),
        best_macro_f1=float(best_macro_f1),
        best_kappa=float(best_kappa),
        final_train_acc=float(final_train_acc),
        final_test_acc=float(final_test_acc),
        final_train_loss=float(final_train_loss),
        final_test_loss=float(final_test_loss),
    )


def summarize_run(run_dir: Path) -> Dict[str, Any]:
    run_dir = run_dir.resolve()
    histories = sorted(run_dir.glob("target_*/history.json"))
    if not histories:
        raise FileNotFoundError(f"No target_*/history.json under {run_dir}")

    per_target: List[TargetMetrics] = []
    for hp in histories:
        per_target.append(_summarize_target(hp))

    best_accs = [t.best_acc for t in per_target]
    best_f1s = [t.best_macro_f1 for t in per_target]
    best_kappas = [t.best_kappa for t in per_target]
    best_epochs = [t.best_epoch for t in per_target]
    final_acc_gaps = [t.final_acc_gap for t in per_target]
    final_loss_gaps = [t.final_loss_gap for t in per_target]

    return {
        "run_dir": str(run_dir),
        "num_targets": len(per_target),
        "mean_best_acc": _mean(best_accs),
        "mean_best_macro_f1": _mean(best_f1s),
        "mean_best_kappa": _mean(best_kappas),
        "best_epoch_distribution": dict(sorted(Counter(best_epochs).items(), key=lambda x: x[0])),
        "mean_final_train_test_acc_gap": _mean(final_acc_gaps),
        "mean_final_test_minus_train_loss_gap": _mean(final_loss_gaps),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="e.g. runs/seed_sample_gmoe_reg")
    args = ap.parse_args()

    out = summarize_run(Path(args.run_dir))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

