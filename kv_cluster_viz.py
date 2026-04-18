"""
ClusterKV-style cosine K-Means on Key vectors + 2D PCA visualization.

Used to plot each token's (mean-pooled KV-head) Key as a point, colored by cluster id.
"""
from __future__ import annotations

import os
import warnings
from typing import Any, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

try:
    _MPL_COLORMAPS = matplotlib.colormaps
except AttributeError:
    _MPL_COLORMAPS = None


def _discrete_cmap(n: int):
    """
    Qualitative colors for n cluster ids 0..n-1.
    tab10 / tab20 only define 10 / 20 distinct colors; k>20 uses cyclic hsv resampled.
    """
    n = max(int(n), 1)
    if _MPL_COLORMAPS is not None:
        if n <= 10:
            return _MPL_COLORMAPS["tab10"].resampled(n)
        if n <= 20:
            return _MPL_COLORMAPS["tab20"].resampled(n)
        return _MPL_COLORMAPS["hsv"].resampled(n)
    # Matplotlib < 3.7
    import matplotlib.cm as cm

    if n <= 10:
        return cm.get_cmap("tab10", n)
    if n <= 20:
        return cm.get_cmap("tab20", n)
    return cm.get_cmap("hsv", n)

try:
    from transformers.cache_utils import Cache
except ImportError:
    Cache = None


def _num_layers(past) -> int:
    if Cache is not None and isinstance(past, Cache):
        if hasattr(past, "num_layers"):
            return past.num_layers()
        return len(past.to_legacy_cache())
    return len(past)


def _layer_key(past, layer_idx: int) -> torch.Tensor:
    """Key tensor [batch, num_kv_heads, seq_len, head_dim]."""
    if Cache is not None and isinstance(past, Cache):
        legacy = past.to_legacy_cache()
        return legacy[layer_idx][0]
    return past[layer_idx][0]


def _bhsd_swap_if_needed(t: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    """
    将 KV 规范为 [B, H, S, D]，其中 S 为序列维（通常为较大的一维）。
    若误把 [B,H,D,S] 当作 [B,H,S,D]，shape[-2] 会变成 head_dim，导致 seq_len 与 keep 索引错位。
    """
    if t.dim() != 4:
        return t, False
    if t.shape[2] == t.shape[3]:
        return t, False
    if t.shape[3] > t.shape[2]:
        return t.transpose(2, 3).contiguous(), True
    return t, False


def _iter_kv_4d_tensors(past_kv: Any):
    if Cache is not None and isinstance(past_kv, Cache):
        legacy = past_kv.to_legacy_cache()
        for layer in legacy:
            for t in layer:
                if isinstance(t, torch.Tensor) and t.dim() == 4:
                    yield t
    else:
        for layer in past_kv:
            for t in layer:
                if isinstance(t, torch.Tensor) and t.dim() == 4:
                    yield t


def kv_seq_lens_after_swap(past_kv: Any) -> List[int]:
    """各 4D KV 张量在规范为 [B,H,S,D] 后的序列长度列表。"""
    lengths: List[int] = []
    for t in _iter_kv_4d_tensors(past_kv):
        t_fix, _ = _bhsd_swap_if_needed(t)
        lengths.append(int(t_fix.shape[2]))
    return lengths


def get_true_kv_seq_len(past_kv: Any) -> int:
    """
    与 segment_ends、build_keep_indices、按层 prune 共用的「物理」序列长度：
    对所有层规范布局后取 **min(S)**，保证同一套 keep 索引对最短的层也不越界。
    """
    lengths = kv_seq_lens_after_swap(past_kv)
    if not lengths:
        raise ValueError("past_key_values 中无 4D KV 张量，无法取序列长度")
    return min(lengths)


def warn_if_kv_seq_lens_mismatch(past_kv: Any) -> None:
    """各层 S 不一致时告警，便于排查 latent 注入或 cache 更新问题。"""
    lengths = kv_seq_lens_after_swap(past_kv)
    if len(set(lengths)) <= 1:
        return
    warnings.warn(
        f"KV 各层规范后序列长度不一致: min={min(lengths)} max={max(lengths)}（已用 min 作为统一 seq_len）。"
        "若持续出现，请检查 generate_latent_batch 是否只更新了部分层或存在截断不一致。",
        UserWarning,
        stacklevel=2,
    )


def past_len_for_kv_cache(past_kv: Any, args) -> int:
    """与 get_true_kv_seq_len 一致（与 segment_ends / ablation 同一坐标系）。"""
    return get_true_kv_seq_len(past_kv)


def _resolve_layer_idx(past, layer_idx: int) -> int:
    n = _num_layers(past)
    if layer_idx < 0:
        return n + layer_idx
    return min(layer_idx, n - 1)


@torch.no_grad()
def cosine_kmeans(
    X: torch.Tensor,
    n_clusters: int,
    n_iter: int = 20,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    X: [N, D] on any device/dtype.
    Returns labels [N] long CPU, centroids [K, D] CPU float32.
    """
    N = X.shape[0]
    if N == 0:
        raise ValueError("empty sequence for clustering")
    k = min(int(n_clusters), N)
    Xw = X.float().cpu()
    g = torch.Generator()
    g.manual_seed(int(seed))
    init_idx = torch.randperm(N, generator=g)[:k]
    centroids = Xw[init_idx].clone()
    eps = 1e-8
    Xn = Xw / (torch.linalg.norm(Xw, dim=-1, keepdim=True) + eps)
    for _ in range(n_iter):
        cn = centroids / (torch.linalg.norm(centroids, dim=-1, keepdim=True) + eps)
        sim = torch.matmul(Xn, cn.T)
        labels = sim.argmax(dim=-1)
        for j in range(k):
            mask = labels == j
            if mask.any():
                centroids[j] = Xw[mask].mean(dim=0)
    cn = centroids / (torch.linalg.norm(centroids, dim=-1, keepdim=True) + eps)
    sim = torch.matmul(Xn, cn.T)
    labels = sim.argmax(dim=-1)
    return labels, centroids


@torch.no_grad()
def pca_2d(X: torch.Tensor) -> torch.Tensor:
    """X: [N, D] float32 CPU -> [N, 2]"""
    X = X.float()
    X = X - X.mean(dim=0, keepdim=True)
    if X.shape[0] < 2:
        return torch.zeros(X.shape[0], 2, device=X.device)
    # q=2 principal directions
    U, S, V = torch.pca_lowrank(X, q=min(2, X.shape[0] - 1, X.shape[1]))
    q_eff = V.shape[1]
    proj = X @ V[:, :q_eff]
    if q_eff == 1:
        pad = torch.zeros(proj.shape[0], 1, device=proj.device, dtype=proj.dtype)
        proj = torch.cat([proj, pad], dim=-1)
    return proj[:, :2]


def compute_slice_cluster_labels(
    past_kv,
    batch_idx: int,
    latent_steps: int,
    n_clusters: int,
    n_iter: int,
    seed: int,
    layer_idx: int = -1,
    slice_start: Optional[int] = None,
    slice_len_fixed: Optional[int] = None,
    seq_len_cap: Optional[int] = None,
):
    """
    在指定层对一段连续位置上的 Key 做余弦 K-Means。
    - slice_start 为 None：与旧行为一致，取序列末尾 latent 段（或 latent_steps==0 时末尾 min(32,·)）。
    - slice_start 给定且 slice_len_fixed 给定：严格用 [start, start+slice_len)（用于段内消融，避免吃到后续 agent 的 KV）。
    - slice_start 给定但 slice_len_fixed 为 None：回退为 min(latent_steps, seq_len-start)（仅用于兼容）。
    - seq_len_cap：若给定，将本层有效 seq_len 限制为 min(本层 S, cap)，与 get_true_kv_seq_len（各层 min）对齐，避免聚类切片与 prune 坐标系不一致。
    Returns:
        labels, slice_start, slice_len, clustering_layer_idx, X
    """
    li = _resolve_layer_idx(past_kv, layer_idx)
    k_layer = _layer_key(past_kv, li)
    k_layer, _ = _bhsd_swap_if_needed(k_layer)
    seq_len = int(k_layer.shape[2])
    if seq_len_cap is not None:
        cap = int(seq_len_cap)
        if cap < 1:
            raise ValueError(f"seq_len_cap 无效: {cap}")
        seq_len = min(seq_len, cap)
    if slice_start is None:
        slice_len = latent_steps if latent_steps > 0 else min(32, seq_len)
        slice_len = min(slice_len, seq_len)
        start = seq_len - slice_len
    else:
        start = int(slice_start)
        if start < 0 or start > seq_len:
            raise ValueError(f"slice_start 越界: {start}, seq_len={seq_len}")
        if slice_len_fixed is not None:
            slice_len = int(slice_len_fixed)
        elif latent_steps > 0:
            slice_len = min(latent_steps, seq_len - start)
        else:
            slice_len = min(32, seq_len - start)
        if slice_len < 1:
            raise ValueError("slice 内 token 数 < 1")
        if start + slice_len > seq_len:
            raise ValueError(f"切片越界: start={start} len={slice_len} seq_len={seq_len}")
    keys = k_layer[batch_idx, :, start : start + slice_len, :].contiguous()
    X = keys.mean(dim=0).float()
    if X.shape[0] < 2:
        raise ValueError("slice 内 token 数 < 2，无法聚类")
    labels, _ = cosine_kmeans(
        X,
        n_clusters=n_clusters,
        n_iter=n_iter,
        seed=seed,
    )
    return labels, start, slice_len, li, X


def maybe_save_kv_cluster_visualization(
    *,
    past_kv,
    batch_idx: int,
    agent_name: str,
    latent_agent_idx: int,
    latent_steps: int,
    args,
    out_counter: int,
    n_clusters: Optional[int] = None,
    n_iter: int = 20,
    layer_idx: int = -1,
    seq_len_cap: Optional[int] = None,
) -> Optional[str]:
    """
    Extract Keys for the last `latent_steps` positions (latent roll-out region) at the chosen layer,
    mean-pool over KV heads, run cosine K-Means, PCA to 2D, save PNG.

    If latent_steps==0, uses the last min(32, seq_len) tokens instead (prompt tail).
    """
    if not getattr(args, "kv_cluster_viz", False):
        return None
    out_dir = getattr(args, "kv_cluster_viz_dir", "kv_cluster_viz_out")
    os.makedirs(out_dir, exist_ok=True)
    if n_clusters is None:
        n_clusters = int(getattr(args, "kv_cluster_n", 8))
    prefix = getattr(args, "kv_cluster_viz_prefix", "sample")

    try:
        labels, _start, slice_len, li, X = compute_slice_cluster_labels(
            past_kv,
            batch_idx,
            latent_steps,
            n_clusters,
            n_iter,
            int(getattr(args, "seed", 42)),
            layer_idx,
            seq_len_cap=seq_len_cap,
        )
    except ValueError:
        return None
    labels_cpu = labels
    xy = pca_2d(X.cpu())

    fig, ax = plt.subplots(figsize=(7, 6))
    n_lab = int(labels_cpu.max().item()) + 1
    cmap = _discrete_cmap(n_lab)
    # 离散簇 id ∈ [0, n_lab-1]，与 resampled(n_lab) 的 n_lab 个色块一一对应
    _vmax = float(n_lab - 1) if n_lab > 1 else 1.0
    sc = ax.scatter(
        xy[:, 0].numpy(),
        xy[:, 1].numpy(),
        c=labels_cpu.numpy(),
        cmap=cmap,
        vmin=0.0,
        vmax=_vmax,
        s=36,
        alpha=0.85,
        edgecolors="k",
        linewidths=0.2,
    )
    plt.colorbar(sc, ax=ax, label="cluster id")
    ax.set_title(
        f"{prefix} #{out_counter} | {agent_name} (agent slot {latent_agent_idx})\n"
        f"layer={li} | tokens=[-{slice_len}:] | cosine K-Means k={min(n_clusters, X.shape[0])}"
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(True, alpha=0.3)
    fname = f"{prefix}_{out_counter}_{agent_name}_slot{latent_agent_idx}_b{batch_idx}.png"
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in fname)
    path = os.path.join(out_dir, safe)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
