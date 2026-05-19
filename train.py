from typing import Any, Dict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from utils import AverageMeter, classification_metrics, to_device


def compute_coral_loss(features: torch.Tensor, subject_ids: torch.Tensor) -> torch.Tensor:
    """Align feature covariance across subjects inside a mixed-subject batch."""
    unique_sids = torch.unique(subject_ids)
    if unique_sids.numel() < 2:
        return features.new_zeros(())

    covs = []
    d = features.size(1)
    for sid in unique_sids:
        sub_features = features[subject_ids == sid]
        if sub_features.size(0) < 2:
            continue
        sub_features = sub_features - sub_features.mean(dim=0, keepdim=True)
        cov = sub_features.t().matmul(sub_features) / (sub_features.size(0) - 1)
        covs.append(cov)

    if len(covs) < 2:
        return features.new_zeros(())

    coral_loss = features.new_zeros(())
    pairs = 0
    for i in range(len(covs)):
        for j in range(i + 1, len(covs)):
            diff = covs[i] - covs[j]
            coral_loss = coral_loss + diff.pow(2).sum() / (4 * d * d)
            pairs += 1
    return coral_loss / pairs


def train_one_epoch(
    model,
    loader: DataLoader,
    optimizer,
    device: torch.device,
    grad_clip: float = 0.0,
    lambda_coral: float = 0.0,
) -> Dict[str, Any]:
    model.train()
    loss_meter = AverageMeter()
    cls_meter = AverageMeter()
    aux_meter = AverageMeter()
    coral_meter = AverageMeter()
    acc_meter = AverageMeter()
    imp_meter = AverageMeter()
    load_meter = AverageMeter()

    last_importance = None
    last_load = None

    for batch in loader:
        batch = to_device(batch, device)
        x, y = batch["x"], batch["y"]
        subject_ids = batch["subject_id"]
        logits, aux = model(x, return_aux=True)
        loss_cls = F.cross_entropy(logits, y)
        loss_aux = aux["aux_loss"]
        if lambda_coral > 0:
            loss_coral = compute_coral_loss(aux["shared_feature"], subject_ids)
        else:
            loss_coral = loss_cls.new_zeros(())
        loss = loss_cls + loss_aux + lambda_coral * loss_coral

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        bs = y.size(0)
        loss_meter.update(loss.item(), bs)
        cls_meter.update(loss_cls.item(), bs)
        aux_meter.update(loss_aux.item(), bs)
        coral_meter.update(loss_coral.item(), bs)
        acc_meter.update((logits.argmax(dim=-1) == y).float().mean().item(), bs)
        imp_meter.update(aux["importance_loss"].item(), bs)
        load_meter.update(aux["load_loss"].item(), bs)
        last_importance = aux["importance"].detach().cpu().tolist()
        last_load = aux["load"].detach().cpu().tolist()

    return {
        "loss": loss_meter.avg,
        "loss_cls": cls_meter.avg,
        "loss_aux": aux_meter.avg,
        "loss_coral": coral_meter.avg,
        "acc": acc_meter.avg,
        "importance_loss": imp_meter.avg,
        "load_loss": load_meter.avg,
        "last_importance": last_importance,
        "last_load": last_load,
    }


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: torch.device, num_classes: int) -> Dict[str, Any]:
    model.eval()
    loss_meter = AverageMeter()
    aux_meter = AverageMeter()
    y_true, y_pred = [], []
    all_topk = []

    for batch in loader:
        batch = to_device(batch, device)
        x, y = batch["x"], batch["y"]
        logits, aux = model(x, return_aux=True)
        loss_cls = F.cross_entropy(logits, y)
        loss = loss_cls + aux["aux_loss"]
        bs = y.size(0)
        loss_meter.update(loss.item(), bs)
        aux_meter.update(aux["aux_loss"].item(), bs)
        pred = logits.argmax(dim=-1)
        y_true.extend(y.detach().cpu().tolist())
        y_pred.extend(pred.detach().cpu().tolist())
        all_topk.extend(aux["topk_idx"].detach().cpu().tolist())

    metrics = classification_metrics(y_true, y_pred, num_classes)
    metrics.update({"loss": loss_meter.avg, "loss_aux": aux_meter.avg, "topk_idx_samples": all_topk[:20]})
    return metrics
