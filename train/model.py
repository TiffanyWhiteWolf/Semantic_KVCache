"""
KV 语义簇三分类器：MultiQueryAttentionPool → 跨簇 TransformerEncoder → Linear。
与 training_plan.md 第四节一致。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn


class MultiQueryAttentionPool(nn.Module):
    """
    变长序列 [N, input_dim] 或批量 [B, N, input_dim]（带 padding mask）→ 固定向量 [output_dim] / [B, output_dim]。
    num_queries 个可学习 query，各自对序列做 softmax 加权聚合。
    """

    def __init__(
        self,
        input_dim: int = 1024,
        output_dim: int = 256,
        num_queries: int = 4,
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.output_dim = output_dim
        self.queries = nn.Parameter(torch.randn(num_queries, output_dim))
        self.key_proj = nn.Linear(input_dim, output_dim, bias=False)
        self.value_proj = nn.Linear(input_dim, output_dim, bias=False)
        self.out_proj = nn.Linear(num_queries * output_dim, output_dim)
        self.scale = output_dim**-0.5

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        x: [N, D] 单条 或 [B, N, D] 批量。
        key_padding_mask: 与 x 同时为批量时必传，形状 [B, N]，True 表示 padding（不参与注意力）。
        """
        squeeze_batch = False
        if x.dim() == 2:
            x = x.unsqueeze(0)
            if key_padding_mask is None:
                key_padding_mask = torch.zeros(
                    x.shape[0], x.shape[1], dtype=torch.bool, device=x.device
                )
            else:
                km = key_padding_mask
                if km.dim() == 1:
                    key_padding_mask = km.unsqueeze(0).to(
                        device=x.device, dtype=torch.bool
                    )
                elif km.dim() == 2:
                    key_padding_mask = km.to(device=x.device, dtype=torch.bool)
                else:
                    raise ValueError(
                        f"key_padding_mask 期望 [N] 或 [B,N]，得到 {tuple(km.shape)}"
                    )
            squeeze_batch = True
        elif x.dim() != 3:
            raise ValueError(
                f"MultiQueryAttentionPool 期望 [N, D] 或 [B, N, D]，得到 {tuple(x.shape)}"
            )
        if key_padding_mask is None:
            key_padding_mask = torch.zeros(
                x.shape[0], x.shape[1], dtype=torch.bool, device=x.device
            )

        out = self._forward_batched(x, key_padding_mask)
        if squeeze_batch:
            out = out.squeeze(0)
        return out

    def _forward_batched(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor
    ) -> torch.Tensor:
        # x: [B, N, D_in], key_padding_mask: [B, N]
        k = self.key_proj(x)
        v = self.value_proj(x)
        scores = torch.einsum("qd,bnd->bqn", self.queries, k) * self.scale
        scores = scores.masked_fill(key_padding_mask.unsqueeze(1), float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)
        pooled = torch.bmm(weights, v)
        flat = pooled.reshape(x.size(0), -1)
        return self.out_proj(flat)


class KVClusterClassifier(nn.Module):
    """
    优先使用 collate 提供的 cluster_ks_padded + cluster_token_pad_mask 做 B×K 次批量池化；
    仍支持 batch_cluster_ks 嵌套 list 的旧接口（较慢）。
    返回 logits [B, k, n_classes]。
    """

    def __init__(
        self,
        input_dim: int = 1024,
        embed_dim: int = 256,
        num_queries: int = 4,
        n_heads: int = 4,
        n_layers: int = 2,
        ffn_dim: int = 512,
        n_clusters: int = 20,
        n_classes: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_clusters = n_clusters
        self.n_classes = n_classes
        self.embed_dim = embed_dim
        self.pool = MultiQueryAttentionPool(input_dim, embed_dim, num_queries)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=n_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.classifier = nn.Linear(embed_dim, n_classes)

    def forward(
        self, batch: Union[Dict[str, Any], Sequence[Sequence[torch.Tensor]]]
    ) -> torch.Tensor:
        device = next(self.parameters()).device
        if isinstance(batch, dict) and "cluster_ks_padded" in batch:
            padded = batch["cluster_ks_padded"].to(device=device, dtype=torch.float32)
            pad_mask = batch["cluster_token_pad_mask"].to(device=device)
            b, k, n, _ = padded.shape
            if k != self.n_clusters:
                raise ValueError(f"簇数 {k} != n_clusters={self.n_clusters}")
            x_flat = padded.reshape(b * k, n, padded.size(-1))
            m_flat = pad_mask.reshape(b * k, n)
            rep = self.pool(x_flat, m_flat)
            rep = rep.view(b, k, self.embed_dim)
            rep = self.transformer(rep)
            return self.classifier(rep)

        # 兼容路径：嵌套 list（旧推理/脚本直接传 cluster_ks；当前 train 的 collate 走上面的 padded 分支）
        if isinstance(batch, dict) and "cluster_ks" in batch:
            batch_cluster_ks = batch["cluster_ks"]
        else:
            batch_cluster_ks = batch
        nest: List[List[torch.Tensor]] = [list(x) for x in batch_cluster_ks]
        if len(nest) == 0:
            raise ValueError("空 batch")
        k0 = len(nest[0])
        reps: List[torch.Tensor] = []
        for b in range(len(nest)):
            if len(nest[b]) != k0:
                raise ValueError(
                    f"簇数不一致: 期望每题 {k0} 簇，题 {b} 有 {len(nest[b])} 簇"
                )
            row = torch.stack(
                [self.pool(ck.to(device=device, dtype=torch.float32)) for ck in nest[b]],
                dim=0,
            )
            reps.append(row)
        x = torch.stack(reps, dim=0)
        x = self.transformer(x)
        return self.classifier(x)
