"""
从 past_key_values 按全局 token 位置提取某簇的 K 向量，reshape 为 [N, num_heads * head_dim]。
与 training_plan.md 3.2 一致，布局与 kv_cluster_viz._layer_key 对齐。
"""
from __future__ import annotations

from typing import List, Sequence

import torch

from kv_cluster_viz import _layer_key, _bhsd_swap_if_needed, _resolve_layer_idx


def extract_cluster_k(
    past_kv,
    cluster_token_indices_0based: Sequence[int],
    layer_idx: int = -1,
) -> torch.Tensor:
    """
    cluster_token_indices_0based: 全局 KV 位置（0-based），与 get_true_kv_seq_len 坐标系一致。
    返回 float32 CPU，[N, H*D]；若为空簇则返回 [1, H*D] 全零占位。
    """
    li = _resolve_layer_idx(past_kv, layer_idx)
    k_full = _layer_key(past_kv, li)
    k_full, _ = _bhsd_swap_if_needed(k_full)
    hdim = int(k_full.shape[1] * k_full.shape[3])
    if len(cluster_token_indices_0based) == 0:
        return torch.zeros(1, hdim, dtype=torch.float32)
    idx = torch.tensor(list(cluster_token_indices_0based), dtype=torch.long, device=k_full.device)
    seq = int(k_full.shape[2])
    if (idx < 0).any() or (idx >= seq).any():
        raise ValueError(f"簇索引越界: seq_len={seq}, max_idx={int(idx.max())}")
    row = k_full[0, :, idx, :]
    out = row.permute(1, 0, 2).reshape(idx.numel(), -1).float().cpu()
    return out


def global_indices_for_cluster(
    labels: torch.Tensor,
    slice_start: int,
    slice_len: int,
    cluster_id: int,
) -> List[int]:
    """labels: [slice_len] 局部簇 id。"""
    out: List[int] = []
    for i in range(slice_len):
        if int(labels[i].item()) == cluster_id:
            out.append(slice_start + i)
    return out
