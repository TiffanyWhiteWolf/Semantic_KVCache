"""
KV 簇消融（注意力分数）：
- 推荐：使用对应 agent（Refiner/Critic）在 generate_latent_batch 最后一格 latent 步前向里的
  output_attentions；query 取该前向中最后一个 query 位置（通常 latent 步 Lq=1），key 列为全局前缀中簇内 token。
- 备选：capture_prefix_attentions 可对 (past_kv + Judger prompt) 单独做一次前向（与消融主流程无关时复用）。
在 head 维平均、簇内 token 上 mean/max，再对各 transformer 层取算术平均。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch


def _past_length(past_key_values: Optional[Tuple]) -> int:
    """与 models._past_length 一致，避免本模块 import models 造成循环依赖。"""
    if not past_key_values:
        return 0
    k = past_key_values[0][0]
    return int(k.shape[-2])


def cluster_global_positions(labels: torch.Tensor, cluster_id: int, slice_start: int) -> List[int]:
    pos: List[int] = []
    for i in range(int(labels.numel())):
        if int(labels[i].item()) == cluster_id:
            pos.append(slice_start + i)
    return pos


def _build_attention_mask_with_past(
    past_kv: Any,
    judger_mask: torch.Tensor,
) -> torch.Tensor:
    """与 generate_text_batch 一致：past 段全 1 + judger 段 mask。"""
    if past_kv is None:
        return judger_mask
    past_len = _past_length(past_kv)
    if past_len <= 0:
        return judger_mask
    b = judger_mask.shape[0]
    past_mask = torch.ones(
        (b, past_len),
        dtype=judger_mask.dtype,
        device=judger_mask.device,
    )
    return torch.cat([past_mask, judger_mask], dim=-1)


@torch.no_grad()
def capture_prefix_attentions(
    model: torch.nn.Module,
    past_kv: Any,
    judger_ids: torch.Tensor,
    judger_mask: torch.Tensor,
) -> Tuple[Tuple[torch.Tensor, ...], int, int]:
    """
    在 baseline 生成之前，对 (past_kv + judger prompt) 做一次前向，返回各层注意力。

    Returns:
        attentions: tuple of [B, H, Lq, Lk] per layer
        past_len: past 序列长度
        lq: 当前步 query 长度（= judger_ids 长度）
    """
    attention_mask = _build_attention_mask_with_past(past_kv, judger_mask)
    past_len = _past_length(past_kv) if past_kv is not None else 0
    lq = int(judger_ids.shape[1])

    out = model(
        input_ids=judger_ids,
        attention_mask=attention_mask,
        past_key_values=past_kv,
        use_cache=True,
        output_attentions=True,
        return_dict=True,
    )
    attn = out.attentions
    if not attn:
        raise RuntimeError(
            "模型未返回 attentions（可能为 SDPA/flash 导致）。可尝试加载模型时 "
            "attn_implementation='eager' 或设置环境变量。"
        )
    return attn, past_len, lq


def attention_stats_for_cluster(
    attentions: Tuple[torch.Tensor, ...],
    *,
    labels: torch.Tensor,
    cluster_id: int,
    slice_start: int,
) -> Dict[str, float]:
    """
    最后一格 query（当前 attentions 张量中 Lq 维的最后一个位置）对各 key 列的注意力；
    簇内全局列索引 p 须落在 [0, Lk)；先对 head 平均，再簇内 mean/max；再对各层取算术平均。
    """
    positions = cluster_global_positions(labels, cluster_id, slice_start)
    if not positions:
        raise ValueError("attention_stats_for_cluster: 空簇")
    layer_means: List[float] = []
    layer_maxs: List[float] = []

    for layer_attn in attentions:
        # [B, H, Lq, Lk]
        lq = int(layer_attn.shape[2])
        lk = int(layer_attn.shape[3])
        q_idx = lq - 1
        for p in positions:
            if p < 0 or p >= lk:
                raise ValueError(
                    f"簇 token 全局位置 p={p} 不在当前层注意力 key 维 [0,{lk}) 内，无法对齐。"
                )
        a = layer_attn[0, :, q_idx, :]  # [H, Lk]
        cols = torch.tensor(positions, device=a.device, dtype=torch.long)
        vals = a[:, cols].float()  # [H, T]
        per_t = vals.mean(dim=0)  # [T] 对 head 平均
        layer_means.append(float(per_t.mean().item()))
        layer_maxs.append(float(per_t.max().item()))

    n = len(attentions)
    return {
        "k_attn_mean": sum(layer_means) / n,
        "k_attn_max": sum(layer_maxs) / n,
    }


def _attention_stats_one_latent_forward(
    attentions: Tuple[torch.Tensor, ...],
    positions: List[int],
    layers_last_k: Optional[int],
) -> Optional[Dict[str, float]]:
    """
    单次 latent 前向（Lq 通常为 1）上，取 query 最后一格对 positions 中落在 [0,Lk) 的 key 列的
    注意力；先 head 平均再 position 平均；再对层平均。layers_last_k 为 None 表示全部层，否则取最后 K 层。
    若该步 Lk 过短导致所有层都没有任何有效 key 列，返回 None。
    """
    if layers_last_k is not None:
        take = min(int(layers_last_k), len(attentions))
        attn_layers = tuple(attentions[-take:])
    else:
        attn_layers = attentions
    layer_means: List[float] = []
    layer_maxs: List[float] = []
    for layer_attn in attn_layers:
        lq = int(layer_attn.shape[2])
        lk = int(layer_attn.shape[3])
        q_idx = lq - 1
        valid_p = [p for p in positions if 0 <= p < lk]
        if not valid_p:
            continue
        a = layer_attn[0, :, q_idx, :]
        cols = torch.tensor(valid_p, device=a.device, dtype=torch.long)
        vals = a[:, cols].float()
        per_t = vals.mean(dim=0)
        layer_means.append(float(per_t.mean().item()))
        layer_maxs.append(float(per_t.max().item()))
    if not layer_means:
        return None
    n = len(layer_means)
    return {
        "k_attn_mean": sum(layer_means) / n,
        "k_attn_max": sum(layer_maxs) / n,
    }


def attention_stats_for_cluster_averaged_latent_steps(
    attentions_per_latent_step: List[Tuple[torch.Tensor, ...]],
    *,
    labels: torch.Tensor,
    cluster_id: int,
    slice_start: int,
    layers_last_k: Optional[int] = 4,
) -> Dict[str, float]:
    """
    对「最后若干个 latent 步」各自做一次与 attention_stats_for_cluster 同构的统计（每层取最后一格 query），
    再在 **latent 步** 维上做算术平均。早先步的 key 长度 Lk 可能尚不足以覆盖聚类切片内最靠前的 token，
    该步在簇内只使用 p < Lk 的列；若某步所有层均无有效列则跳过该步。
    layers_last_k：每个 latent 步上只取 Transformer 最后 K 层（与仅取最后 4 层再跨层平均一致）。
    """
    positions = cluster_global_positions(labels, cluster_id, slice_start)
    if not positions:
        raise ValueError("attention_stats_for_cluster_averaged_latent_steps: 空簇")
    step_means: List[float] = []
    step_maxs: List[float] = []
    for step_tuple in attentions_per_latent_step:
        d = _attention_stats_one_latent_forward(step_tuple, positions, layers_last_k)
        if d is not None:
            step_means.append(d["k_attn_mean"])
            step_maxs.append(d["k_attn_max"])
    if not step_means:
        raise ValueError(
            "attention_stats_for_cluster_averaged_latent_steps: 所有 latent 步均无有效 key 列对齐该簇"
        )
    return {
        "k_attn_mean": sum(step_means) / len(step_means),
        "k_attn_max": sum(step_maxs) / len(step_maxs),
    }
