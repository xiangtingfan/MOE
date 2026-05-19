"""EEG Sample-level GMoE model.

Input shape: [B, T, 5, 62]
Model: shared graph-causal temporal blocks + final sample-level cosine top-k MoE expert block.
"""

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EEGGMoEConfig:
    in_bands: int = 5
    num_channels: int = 62
    time_window: int = 5
    hidden_dim: int = 32
    num_classes: int = 3
    num_layers: int = 4              # total graph-temporal layers; last one is MoE expert layer
    num_experts: int = 4
    top_k: int = 2
    heads: int = 4
    dim_head: int = 32
    dropout: float = 0.3
    pool: str = "cls"               # cls or mean
    lambda_importance: float = 0.01
    lambda_load: float = 0.01
    router_noise_std: float = 0.1
    router_init_scale: float = 10.0
    moe_expert_type: str = "ffn"     # ffn or graph
    moe_layer_scope: str = "final"   # final or all
    ffn_expansion: int = 2
    ffn_hidden_dim: int = 128
    moe_residual_scale: float = 1.0  # 1.0 keeps the original MoE output; lower values make MoE a smaller residual update.
    classifier_type: str = "mlp"     # linear or mlp
    classifier_hidden_dim: int = 128


class MultiHeadTokenAttention(nn.Module):
    """Self-attention over the temporal token sequence [B, L, D]."""

    def __init__(self, dim: int, heads: int = 4, dim_head: int = 32, dropout: float = 0.0):
        super().__init__()
        inner_dim = heads * dim_head
        self.heads = heads
        self.scale = dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D]
        b, l, _ = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = [t.view(b, l, self.heads, -1).transpose(1, 2) for t in qkv]  # [B, H, L, Dh]
        attn = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)  # [B, H, L, Dh]
        out = out.transpose(1, 2).contiguous().view(b, l, -1)
        return self.to_out(out)


class GraphConv(nn.Module):
    """Graph convolution over EEG channels.

    Input:  x [B, L, C, H]
    Output: y [B, L, C, Hout]
    """

    def __init__(self, input_dim: int, output_dim: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(input_dim, output_dim))
        self.bias = nn.Parameter(torch.zeros(output_dim)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    @staticmethod
    def normalize_adjacency(a: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        # a: [C, C]
        degree = a.sum(dim=-1).clamp_min(eps)
        d_inv_sqrt = degree.pow(-0.5)
        return d_inv_sqrt[:, None] * a * d_inv_sqrt[None, :]

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        support = torch.matmul(x, self.weight)  # [B, L, C, Hout]
        a_norm = self.normalize_adjacency(adjacency)
        out = torch.einsum("ij,bljh->blih", a_norm, support)
        if self.bias is not None:
            out = out + self.bias
        return out


class GraphCausalTemporalBlock(nn.Module):
    """Shared graph-temporal block.

    It keeps the representation shape unchanged: [B, L, C*H] -> [B, L, C*H].
    """

    def __init__(
        self,
        num_channels: int,
        hidden_dim: int,
        heads: int,
        dim_head: int,
        dropout: float,
    ):
        super().__init__()
        self.num_channels = num_channels
        self.hidden_dim = hidden_dim
        self.dim = num_channels * hidden_dim

        self.attn_norm = nn.LayerNorm(self.dim)
        self.attn = MultiHeadTokenAttention(self.dim, heads=heads, dim_head=dim_head, dropout=dropout)

        self.gcn_norm = nn.LayerNorm(hidden_dim)
        self.gcn = GraphConv(hidden_dim, hidden_dim)

        # causal temporal convolution for each EEG channel across token/time dimension
        self.temporal_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=0)
        self.out_norm = nn.LayerNorm(self.dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C*H]
        b, l, _ = x.shape
        c, h = self.num_channels, self.hidden_dim

        # temporal token attention
        x = x + self.attn(self.attn_norm(x))

        # graph convolution over channels for every token
        node_x = x.view(b, l, c, h)
        g = self.gcn_norm(node_x)
        g = self.gcn(g, adjacency)
        node_x = node_x + self.dropout(self.act(g))

        # causal temporal convolution over L for every EEG channel
        # [B, L, C, H] -> [B*C, H, L]
        t = node_x.permute(0, 2, 3, 1).contiguous().view(b * c, h, l)
        t = F.pad(t, (2, 0))  # left causal padding for kernel size 3
        t = self.temporal_conv(t)
        t = t.view(b, c, h, l).permute(0, 3, 1, 2).contiguous()
        node_x = node_x + self.dropout(self.act(t))

        out = node_x.view(b, l, c * h)
        out = self.out_norm(out)
        return out


class CosineTopKRouter(nn.Module):
    """Sample-level cosine top-k router.

    Input z: [B, D]
    Output gates: [B, E], sparse, only top-k experts are non-zero for each sample.
    """

    def __init__(
        self,
        dim: int,
        num_experts: int,
        top_k: int,
        init_scale: float = 10.0,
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
        # z: [B, D]
        z_norm = F.normalize(z, dim=-1)
        key_norm = F.normalize(self.expert_keys, dim=-1)
        logits = torch.matmul(z_norm, key_norm.t())
        logits = logits * self.logit_scale.exp().clamp(max=100.0)

        if self.training and self.noise_std > 0:
            logits = logits + torch.randn_like(logits) * self.noise_std

        topk_val, topk_idx = torch.topk(logits, k=self.top_k, dim=-1)  # [B, k]
        topk_weight = torch.softmax(topk_val, dim=-1)                  # [B, k]
        gates = torch.zeros_like(logits)
        gates.scatter_(dim=1, index=topk_idx, src=topk_weight)          # [B, E]

        importance = gates.sum(dim=0)                                  # [E]
        importance_loss = self.cv_squared(importance)

        load = torch.zeros(self.num_experts, device=z.device, dtype=z.dtype)
        load.scatter_add_(0, topk_idx.reshape(-1), torch.ones(z.size(0) * self.top_k, device=z.device, dtype=z.dtype))
        load_loss = self.cv_squared(load)

        aux = {
            "router_logits": logits.detach(),
            "topk_idx": topk_idx.detach(),
            "gates": gates.detach(),
            "importance": importance.detach(),
            "load": load.detach(),
            "importance_loss": importance_loss,
            "load_loss": load_loss,
        }
        return gates, aux


class MoEGraphTemporalLayer(nn.Module):
    """Final MoE layer: each expert is a graph-causal temporal block."""

    def __init__(self, cfg: EEGGMoEConfig, dim: int):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.top_k
        self.lambda_importance = cfg.lambda_importance
        self.lambda_load = cfg.lambda_load
        self.moe_residual_scale = cfg.moe_residual_scale
        self.router = CosineTopKRouter(
            dim=dim,
            num_experts=cfg.num_experts,
            top_k=cfg.top_k,
            init_scale=cfg.router_init_scale,
            noise_std=cfg.router_noise_std,
        )
        self.experts = nn.ModuleList([
            GraphCausalTemporalBlock(
                num_channels=cfg.num_channels,
                hidden_dim=cfg.hidden_dim,
                heads=cfg.heads,
                dim_head=cfg.dim_head,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.num_experts)
        ])

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # x: [B, L, D]
        z_router = x[:, 0]  # CLS sample-level representation, [B, D]
        gates, aux = self.router(z_router)  # [B, E]

        expert_outs = torch.stack([expert(x, adjacency) for expert in self.experts], dim=1)  # [B, E, L, D]
        x_moe = torch.sum(gates[:, :, None, None] * expert_outs, dim=1)  # [B, L, D]
        x_moe = x + self.moe_residual_scale * (x_moe - x)

        aux_loss = self.lambda_importance * aux["importance_loss"] + self.lambda_load * aux["load_loss"]
        aux["aux_loss"] = aux_loss
        return x_moe, aux


class FFNExpert(nn.Module):
    """Lightweight token-wise FFN expert over [B, L, D]."""

    def __init__(self, dim: int, expansion: int = 2, dropout: float = 0.3, hidden_dim: int = None):
        super().__init__()
        hidden = hidden_dim if hidden_dim is not None and hidden_dim > 0 else dim * expansion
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
    """Final MoE layer: each expert is a lightweight FFN expert."""

    def __init__(self, cfg: EEGGMoEConfig, dim: int):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.top_k
        self.lambda_importance = cfg.lambda_importance
        self.lambda_load = cfg.lambda_load
        self.moe_residual_scale = cfg.moe_residual_scale
        self.router = CosineTopKRouter(
            dim=dim,
            num_experts=cfg.num_experts,
            top_k=cfg.top_k,
            init_scale=cfg.router_init_scale,
            noise_std=cfg.router_noise_std,
        )
        self.experts = nn.ModuleList([
            FFNExpert(
                dim=dim,
                expansion=cfg.ffn_expansion,
                dropout=cfg.dropout,
                hidden_dim=cfg.ffn_hidden_dim,
            )
            for _ in range(cfg.num_experts)
        ])

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        z_router = x[:, 0]
        gates, aux = self.router(z_router)
        expert_outs = torch.stack([expert(x) for expert in self.experts], dim=1)  # [B, E, L, D]
        x_moe = torch.sum(gates[:, :, None, None] * expert_outs, dim=1)
        x_moe = x + self.moe_residual_scale * (x_moe - x)

        aux_loss = self.lambda_importance * aux["importance_loss"] + self.lambda_load * aux["load_loss"]
        aux["aux_loss"] = aux_loss
        return x_moe, aux


class EEGSampleGMoE(nn.Module):
    """EEG sample-level graph temporal GMoE.

    Input: [B, T, 5, 62]
    Output: logits [B, num_classes]
    """

    def __init__(self, cfg: EEGGMoEConfig):
        super().__init__()
        if cfg.num_layers < 2:
            raise ValueError("num_layers should be >= 2: at least one shared block and one MoE expert block")
        if cfg.pool not in {"cls", "mean"}:
            raise ValueError("pool must be 'cls' or 'mean'")
        if cfg.moe_expert_type not in {"ffn", "graph"}:
            raise ValueError("moe_expert_type must be 'ffn' or 'graph'")
        if cfg.moe_layer_scope not in {"final", "all"}:
            raise ValueError("moe_layer_scope must be 'final' or 'all'")
        if cfg.classifier_type not in {"linear", "mlp"}:
            raise ValueError("classifier_type must be 'linear' or 'mlp'")
        self.cfg = cfg
        self.num_channels = cfg.num_channels
        self.hidden_dim = cfg.hidden_dim
        self.dim = cfg.num_channels * cfg.hidden_dim
        self.pool = cfg.pool

        raw_dim = cfg.in_bands * cfg.num_channels
        self.cls_token = nn.Parameter(torch.randn(1, 1, raw_dim) * 0.02)
        self.pos_embedding = nn.Parameter(torch.randn(1, cfg.time_window + 1, raw_dim) * 0.02)
        self.input_norm = nn.LayerNorm(raw_dim)

        # node-level frequency embedding: 5 band features -> hidden_dim for each EEG channel node
        self.band_embedder = nn.Linear(cfg.in_bands, cfg.hidden_dim)

        if cfg.moe_layer_scope == "all":
            self.shared_layers = nn.ModuleList([self._make_moe_layer(cfg) for _ in range(cfg.num_layers - 1)])
        else:
            self.shared_layers = nn.ModuleList([
                GraphCausalTemporalBlock(
                    num_channels=cfg.num_channels,
                    hidden_dim=cfg.hidden_dim,
                    heads=cfg.heads,
                    dim_head=cfg.dim_head,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.num_layers - 1)
            ])
        self.moe_layer = self._make_moe_layer(cfg)
        if cfg.classifier_type == "mlp":
            hidden = cfg.classifier_hidden_dim if cfg.classifier_hidden_dim > 0 else max(32, self.dim // 4)
            self.classifier = nn.Sequential(
                nn.LayerNorm(self.dim),
                nn.Linear(self.dim, hidden),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.LayerNorm(hidden),
                nn.Linear(hidden, cfg.num_classes),
            )
        else:
            self.classifier = nn.Sequential(
                nn.LayerNorm(self.dim),
                nn.Dropout(cfg.dropout),
                nn.Linear(self.dim, cfg.num_classes),
            )

        # Learnable symmetric adjacency lower-triangle parameters.
        xs, ys = torch.tril_indices(cfg.num_channels, cfg.num_channels, offset=-1)
        self.register_buffer("adj_xs", xs)
        self.register_buffer("adj_ys", ys)
        self.adj_values = nn.Parameter(torch.empty(xs.numel()))
        nn.init.uniform_(self.adj_values, a=0.0, b=1.0)

    def _make_moe_layer(self, cfg: EEGGMoEConfig) -> nn.Module:
        if cfg.moe_expert_type == "ffn":
            return MoEFFNLayer(cfg, dim=self.dim)
        return MoEGraphTemporalLayer(cfg, dim=self.dim)

    def build_adjacency(self, device: torch.device) -> torch.Tensor:
        c = self.cfg.num_channels
        a = torch.zeros(c, c, device=device)
        # Softplus keeps learned off-diagonal edges non-negative.
        vals = F.softplus(self.adj_values)
        a[self.adj_xs, self.adj_ys] = vals
        a = a + a.t() + torch.eye(c, device=device)
        return a

    def encode_input(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F, C]
        b, t, f, c = x.shape
        if f != self.cfg.in_bands or c != self.cfg.num_channels:
            raise ValueError(f"Expected x [B,T,{self.cfg.in_bands},{self.cfg.num_channels}], got {tuple(x.shape)}")
        if t != self.cfg.time_window:
            raise ValueError(f"Expected time_window={self.cfg.time_window}, got T={t}")

        # [B, T, F, C] -> [B, T, F*C]
        x = x.reshape(b, t, f * c)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1)                       # [B, T+1, F*C]
        x = x + self.pos_embedding[:, : t + 1]
        x = self.input_norm(x)

        # [B, T+1, F*C] -> [B, T+1, F, C] -> [B, T+1, C, F]
        x = x.view(b, t + 1, f, c).permute(0, 1, 3, 2).contiguous()
        x = self.band_embedder(x)                            # [B, T+1, C, H]
        x = x.reshape(b, t + 1, c * self.hidden_dim)          # [B, T+1, C*H]
        return x

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        h = self.encode_input(x)
        adjacency = self.build_adjacency(x.device)

        shared_aux_losses = []
        for layer in self.shared_layers:
            if isinstance(layer, (MoEGraphTemporalLayer, MoEFFNLayer)):
                h, layer_aux = layer(h, adjacency)
                shared_aux_losses.append(layer_aux["aux_loss"])
            else:
                h = layer(h, adjacency)

        h_before_moe = h[:, 0]
        h, aux = self.moe_layer(h, adjacency)
        if shared_aux_losses:
            aux["aux_loss"] = aux["aux_loss"] + torch.stack(shared_aux_losses).sum()
            aux["shared_aux_loss"] = torch.stack(shared_aux_losses).sum().detach()
        pooled = h[:, 0] if self.pool == "cls" else h.mean(dim=1)
        logits = self.classifier(pooled)

        if return_aux:
            aux["shared_feature"] = h_before_moe
            return logits, aux
        return logits
