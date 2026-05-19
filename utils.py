import json
import os
import random
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Iterable, List

import numpy as np
import scipy.linalg
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def _inv_sqrtm_spd(matrix: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    matrix = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = scipy.linalg.eigh(matrix)
    eigvals = np.clip(eigvals, eps, None)
    inv_sqrt = eigvecs @ np.diag(eigvals ** -0.5) @ eigvecs.T
    return inv_sqrt.astype(np.float32)


def euclidean_alignment_man(x: np.ndarray, mode: str = "mean_band", eps: float = 1e-5) -> np.ndarray:
    """Euclidean alignment for EEG windows.

    x: [N, T, F, C], where C is the EEG channel dimension.
    mode:
      - mean_band: compute one channel covariance from band-averaged features.
      - per_band: compute one channel covariance per frequency band.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 4:
        raise ValueError(f"Expected x [N,T,F,C], got {x.shape}")
    _, _, f, c = x.shape
    mode = (mode or "mean_band").lower()

    if mode == "mean_band":
        x_for_cov = x.mean(axis=2).reshape(-1, c)
        cov = (x_for_cov.T @ x_for_cov) / max(1, x_for_cov.shape[0])
        cov = cov + eps * np.eye(c, dtype=np.float64)
        transform = _inv_sqrtm_spd(cov, eps=eps)
        return np.matmul(x, transform).astype(np.float32)

    if mode == "per_band":
        x_aligned = np.empty_like(x, dtype=np.float32)
        for band in range(f):
            x_for_cov = x[:, :, band, :].reshape(-1, c)
            cov = (x_for_cov.T @ x_for_cov) / max(1, x_for_cov.shape[0])
            cov = cov + eps * np.eye(c, dtype=np.float64)
            transform = _inv_sqrtm_spd(cov, eps=eps)
            x_aligned[:, :, band, :] = x[:, :, band, :] @ transform
        return x_aligned

    raise ValueError(f"Unknown EA mode: {mode}")


def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    pred = logits.argmax(dim=-1)
    return (pred == y).float().mean().item()


def confusion_matrix_np(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def per_class_f1_from_cm(cm: np.ndarray) -> List[float]:
    f1s = []
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        denom = 2 * tp + fp + fn
        f1s.append(0.0 if denom == 0 else (2 * tp) / denom)
    return [float(f1) for f1 in f1s]


def macro_f1_from_cm(cm: np.ndarray) -> float:
    f1s = per_class_f1_from_cm(cm)
    return float(np.mean(f1s))


def cohen_kappa_from_cm(cm: np.ndarray) -> float:
    total = cm.sum()
    if total == 0:
        return 0.0
    po = np.trace(cm) / total
    pe = (cm.sum(axis=0) * cm.sum(axis=1)).sum() / (total * total)
    if abs(1 - pe) < 1e-12:
        return 0.0
    return float((po - pe) / (1 - pe))


def classification_metrics(y_true: List[int], y_pred: List[int], num_classes: int) -> Dict[str, Any]:
    y_true_np = np.asarray(y_true, dtype=np.int64)
    y_pred_np = np.asarray(y_pred, dtype=np.int64)
    cm = confusion_matrix_np(y_true_np, y_pred_np, num_classes)
    acc = float((y_true_np == y_pred_np).mean()) if y_true_np.size else 0.0
    per_class_f1 = per_class_f1_from_cm(cm)
    return {
        "acc": acc,
        "macro_f1": float(np.mean(per_class_f1)),
        "per_class_f1": per_class_f1,
        "kappa": cohen_kappa_from_cm(cm),
        "confusion_matrix": cm.tolist(),
    }


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    @property
    def avg(self) -> float:
        return self.sum / max(1, self.count)

    def update(self, value: float, n: int = 1):
        self.sum += float(value) * n
        self.count += n


def save_json(obj: Any, path: str) -> None:
    ensure_dir(os.path.dirname(path))
    def default(o):
        if is_dataclass(o):
            return asdict(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.integer, np.floating)):
            return o.item()
        raise TypeError(f"Object of type {type(o)} is not JSON serializable")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=default)


def load_yaml_or_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if path.endswith(".json"):
        return json.loads(text)
    try:
        import yaml
        return yaml.safe_load(text)
    except ImportError as exc:
        raise ImportError("Please install pyyaml or use a JSON config file.") from exc
