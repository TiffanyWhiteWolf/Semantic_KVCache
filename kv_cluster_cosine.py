"""
KV 簇消融的余弦分析：用「对应 agent（Critic/Refiner）latent 推理结束时」的 hidden（与原来相同，仍为最后一层输出）
依次经每一层的 k_proj 映射到各层 K 空间，与同层 KV 中该簇 token 的 Key 算余弦；
对每层得到簇内 mean / max（对 token），再对所有层取算术平均作为 k_cosine_mean / k_cosine_max。
"""
from __future__ import annotations

import warnings
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

from kv_cluster_viz import _bhsd_swap_if_needed, _layer_key


def _get_decoder_layers(model: torch.nn.Module):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise ValueError("无法定位 decoder layers（期望 model.model.layers）")


def project_hidden_to_k_heads(
    hidden_1d: torch.Tensor,
    k_proj: torch.nn.Module,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """
    hidden: [H] 或 [1,H]
    Returns: [num_kv_heads, head_dim]
    """
    if hidden_1d.dim() == 1:
        hidden_1d = hidden_1d.unsqueeze(0)
    kv = k_proj(hidden_1d)  # [1, num_kv_heads * head_dim]
    out = kv.view(1, num_kv_heads, head_dim)[0]
    return out


def infer_kv_head_shape(model: torch.nn.Module, k_proj: torch.nn.Module) -> Tuple[int, int]:
    cfg = model.config
    out_dim = int(k_proj.weight.shape[0])
    n_kv = int(getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 1)))
    if out_dim % n_kv != 0:
        raise ValueError(f"k_proj out_dim={out_dim} 不能整除 num_key_value_heads={n_kv}")
    head_dim = out_dim // n_kv
    return n_kv, head_dim


def build_query_k_projections_all_layers(
    query_hidden: torch.Tensor,
    model: torch.nn.Module,
) -> Dict[int, torch.Tensor]:
    """
    用同一 query_hidden（latent 结束时的最后一层 hidden [D]）逐层过 k_proj，得到每层 K 空间向量 [Hkv, D]。
    跳过无 k_proj 的层（如部分融合注意力）。
    """
    out: Dict[int, torch.Tensor] = {}
    skipped: List[int] = []
    for layer_idx, layer in enumerate(_get_decoder_layers(model)):
        attn = layer.self_attn
        if not hasattr(attn, "k_proj"):
            skipped.append(layer_idx)
            continue
        k_proj = attn.k_proj
        n_kv, head_dim = infer_kv_head_shape(model, k_proj)
        qh = query_hidden.to(device=k_proj.weight.device, dtype=k_proj.weight.dtype)
        kph = project_hidden_to_k_heads(qh, k_proj, n_kv, head_dim)
        out[layer_idx] = kph
    if skipped:
        warnings.warn(
            f"以下层无 k_proj，已跳过余弦: {skipped}",
            UserWarning,
            stacklevel=2,
        )
    if not out:
        raise ValueError("所有层均无 k_proj，无法计算层间余弦。")
    return out


def cluster_global_positions(labels: torch.Tensor, cluster_id: int, slice_start: int) -> List[int]:
    """簇内 token 在完整序列中的全局位置索引。"""
    pos: List[int] = []
    for i in range(int(labels.numel())):
        if int(labels[i].item()) == cluster_id:
            pos.append(slice_start + i)
    return pos


def gather_keys_at_positions(
    past_kv: Any,
    layer_idx: int,
    positions: List[int],
    batch_idx: int = 0,
) -> torch.Tensor:
    """
    取指定层 Key 在序列位置上的向量，形状 [T, num_kv_heads, head_dim]（已按 _bhsd_swap 规范）。
    """
    if not positions:
        raise ValueError("gather_keys_at_positions: positions 为空")
    k = _layer_key(past_kv, layer_idx)
    k_fix, _ = _bhsd_swap_if_needed(k)
    S = int(k_fix.shape[2])
    rows = []
    for p in positions:
        if p < 0 or p >= S:
            raise ValueError(f"Key 位置越界: p={p}, S={S}, layer={layer_idx}")
        rows.append(k_fix[batch_idx, :, p, :].detach())
    return torch.stack(rows, dim=0)


def cosine_per_token_mean_heads(
    k_proj_heads: torch.Tensor,
    keys_tokens: torch.Tensor,
) -> torch.Tensor:
    """
    k_proj_heads: [Hkv, D]
    keys_tokens: [T, Hkv, D]
    Returns: [T] 每个 token 上各 head 余弦的均值
    """
    a = F.normalize(k_proj_heads.float(), dim=-1)
    b = F.normalize(keys_tokens.float(), dim=-1)
    sim = (a.unsqueeze(0) * b).sum(dim=-1)  # [T, Hkv]
    return sim.mean(dim=-1)


def cosine_stats_for_cluster(
    past_kv: Any,
    *,
    model: torch.nn.Module,
    qk_by_layer: Dict[int, torch.Tensor],
    labels: torch.Tensor,
    cluster_id: int,
    slice_start: int,
) -> Dict[str, float]:
    """
    对每一层：K_proj_l = k_proj_l(query_hidden) 与该簇 token 在本层 KV 中的 Key 算余弦，
    得到该层簇内 token 的 mean、max；再对所有层分别取算术平均。
    """
    positions = cluster_global_positions(labels, cluster_id, slice_start)
    layer_means: List[float] = []
    layer_maxs: List[float] = []
    for layer_idx in sorted(qk_by_layer.keys()):
        kph = qk_by_layer[layer_idx]
        keys = gather_keys_at_positions(past_kv, layer_idx, positions, batch_idx=0)
        if keys.shape[1] != kph.shape[0] or keys.shape[2] != kph.shape[1]:
            raise ValueError(
                f"层 {layer_idx}: K 与 k_proj 形状不一致 keys={tuple(keys.shape)} k_proj_heads={tuple(kph.shape)}"
            )
        per_t = cosine_per_token_mean_heads(kph, keys)
        layer_means.append(float(per_t.mean().item()))
        layer_maxs.append(float(per_t.max().item()))
    n = len(layer_means)
    return {
        "k_cosine_mean": sum(layer_means) / n,
        "k_cosine_max": sum(layer_maxs) / n,
    }
