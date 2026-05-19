"""Simple Transformer-MoE model without CLS or GNN experts.

Input: [B, T, 5, 62]
Tokens: T time-window tokens, each with 5 * 62 = 310 DE features.
"""

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SimpleTransformerMoEConfig:
    in_bands: int = 5
    num_channels: int = 62
    time_window: int = 5
    hidden_dim: int = 64
    num_classes: int = 3
    num_layers: int = 2
    num_experts: int = 4
    top_k: int = 2
    heads: int = 4
    dropout: float = 0.3
    ffn_expansion: int = 2
    lambda_importance: float = 0.01
    lambda_load: float = 0.01
    router_noise_std: float = 0.1
    router_init_scale: float = 3.0
    moe_residual_scale: float = 1.0
    router_dim: int = 0
    input_encoder: str = "flat"  # flat or spatial_squeeze


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float, ffn_expansion: int):
        super().__init__()
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        hidden = dim * ffn_expansion
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.attn_norm(x)
        attn_out, _ = self.attn(z, z, z, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x


class CosineTopKRouter(nn.Module):
    def __init__(
        self,
        dim: int,
        num_experts: int,
        top_k: int,
        init_scale: float = 3.0,
        noise_std: float = 0.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        if top_k < 1 or top_k > num_experts:
            raise ValueError(f"top_k must be in [1, num_experts], got top_k={top_k}, num_experts={num_experts}")
        self.dim = dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.noise_std = noise_std
        self.eps = eps
        self.expert_keys = nn.Parameter(torch.randn(num_experts, dim))
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(float(init_scale))))

    def cv_squared(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() <= 1:
            return torch.zeros((), device=x.device, dtype=x.dtype)
        mean = x.float().mean()
        var = x.float().var(unbiased=False)
        return var / (mean.pow(2) + self.eps)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        z_norm = F.normalize(z, dim=-1)
        key_norm = F.normalize(self.expert_keys, dim=-1)
        logits = z_norm.matmul(key_norm.t())
        logits = logits * self.logit_scale.exp().clamp(max=100.0)
        if self.training and self.noise_std > 0:
            logits = logits + torch.randn_like(logits) * self.noise_std

        topk_val, topk_idx = torch.topk(logits, k=self.top_k, dim=-1)
        topk_gate = torch.softmax(topk_val, dim=-1)
        gates = torch.zeros_like(logits)
        gates.scatter_(dim=-1, index=topk_idx, src=topk_gate)

        importance = gates.sum(dim=0)
        load = (gates > 0).float().sum(dim=0)
        aux = {
            "topk_idx": topk_idx.detach(),
            "gates": gates.detach(),
            "importance": importance.detach(),
            "load": load.detach(),
            "importance_loss": self.cv_squared(importance),
            "load_loss": self.cv_squared(load),
        }
        return gates, aux


class FFNExpert(nn.Module):
    def __init__(self, dim: int, expansion: int, dropout: float):
        super().__init__()
        hidden = dim * expansion
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class MoEFFNLayer(nn.Module):
    def __init__(self, cfg: SimpleTransformerMoEConfig):
        super().__init__()
        self.lambda_importance = cfg.lambda_importance
        self.lambda_load = cfg.lambda_load
        self.moe_residual_scale = cfg.moe_residual_scale
        router_dim = cfg.router_dim if cfg.router_dim and cfg.router_dim > 0 else cfg.hidden_dim
        self.router_proj = nn.Linear(cfg.hidden_dim, router_dim) if router_dim != cfg.hidden_dim else nn.Identity()
        self.router = CosineTopKRouter(
            dim=router_dim,
            num_experts=cfg.num_experts,
            top_k=cfg.top_k,
            init_scale=cfg.router_init_scale,
            noise_std=cfg.router_noise_std,
        )
        self.experts = nn.ModuleList([
            FFNExpert(cfg.hidden_dim, cfg.ffn_expansion, cfg.dropout)
            for _ in range(cfg.num_experts)
        ])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        z_router = self.router_proj(x.mean(dim=1))
        gates, aux = self.router(z_router)
        expert_outs = torch.stack([expert(x) for expert in self.experts], dim=1)
        x_moe = torch.sum(gates[:, :, None, None] * expert_outs, dim=1)
        x_moe = x + self.moe_residual_scale * (x_moe - x)

        aux["aux_loss"] = (
            self.lambda_importance * aux["importance_loss"]
            + self.lambda_load * aux["load_loss"]
        )
        return x_moe, aux


class SimpleTransformerMoE(nn.Module):
    def __init__(self, cfg: SimpleTransformerMoEConfig):
        super().__init__()
        if cfg.hidden_dim % cfg.heads != 0:
            raise ValueError("hidden_dim must be divisible by heads")
        if cfg.input_encoder not in {"flat", "spatial_squeeze"}:
            raise ValueError("input_encoder must be 'flat' or 'spatial_squeeze'")
        self.cfg = cfg
        self.input_dim = cfg.in_bands * cfg.num_channels
        if cfg.input_encoder == "spatial_squeeze":
            self.input_proj = None
            self.channel_proj = nn.Linear(cfg.in_bands, cfg.hidden_dim)
        else:
            self.input_proj = nn.Linear(self.input_dim, cfg.hidden_dim)
            self.channel_proj = None
        self.input_norm = nn.LayerNorm(cfg.hidden_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, cfg.time_window, cfg.hidden_dim) * 0.02)
        self.shared_layers = nn.ModuleList([
            TransformerBlock(cfg.hidden_dim, cfg.heads, cfg.dropout, cfg.ffn_expansion)
            for _ in range(cfg.num_layers)
        ])
        self.moe_layer = MoEFFNLayer(cfg)
        self.classifier = nn.Sequential(
            nn.LayerNorm(cfg.hidden_dim),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.num_classes),
        )

    def encode_input(self, x: torch.Tensor) -> torch.Tensor:
        b, t, f, c = x.shape
        if t != self.cfg.time_window or f != self.cfg.in_bands or c != self.cfg.num_channels:
            raise ValueError(
                f"Expected x [B,{self.cfg.time_window},{self.cfg.in_bands},{self.cfg.num_channels}], got {tuple(x.shape)}"
            )
        if self.cfg.input_encoder == "spatial_squeeze":
            x = x.permute(0, 1, 3, 2).contiguous()
            x = self.channel_proj(x)
            x = x.mean(dim=2)
        else:
            x = x.reshape(b, t, f * c)
            x = self.input_proj(x)
        x = self.input_norm(x + self.pos_embedding[:, :t])
        return x

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        h = self.encode_input(x)
        for layer in self.shared_layers:
            h = layer(h)

        shared_feature = h.mean(dim=1)
        h, aux = self.moe_layer(h)
        pooled = h.mean(dim=1)
        logits = self.classifier(pooled)

        if return_aux:
            aux["shared_feature"] = shared_feature
            return logits, aux
        return logits
