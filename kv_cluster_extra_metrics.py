"""
语义簇 KV 的额外分析指标（与 kv_cluster_ablation / kv_cluster_viz 同一坐标系）：

- 簇内 token 的平均预测熵：须由 generate_latent_batch(need_rollout_metrics=True) 在真实前向中记录的
  每位置 logits 熵张量 entropy_per_pos_global（与 KV 序列对齐），勿用 pad 伪造整段 forward。
- 簇内 K（mean-pool 头）平均成对余弦相似度（Intra-cluster Consistency）
- AnswerSim：簇质心与 last_hidden 经聚类层 k_proj 再对头维 mean 的余弦（推荐 answer_ref=last_hidden_k）
- last_slice_token_k：用切片内时间上最后一个 token 的 K 向量 X[-1]；仅代表「该段末尾状态」，
  若末尾为格式化/噪声 token 则语义参考性弱，请谨慎解读。
- 相邻最后一层 hidden 的 L2：Δ_t = ||h_t - h_{t-1}||_2，来自同一套 rollout_hidden 轨迹。

entropy_per_pos_global / rollout_hidden_last：长度均须为 get_true_kv_seq_len(past_kv)。主流程按 Planner→Critic→Refiner
顺序拼接各 agent 一次 generate_latent_batch(need_rollout_metrics=True) 的输出；单次 agent 内轨迹长度为
「本段 prompt 在当次前向中的 token 数 + latent_steps」，与当次写入 KV 的新增步数一致，三段拼接后与全局 seq_len 对齐。

ablation_scope 为 refiner / critic 时共用同一份全局 H、E；差异仅在于 resolve_slice_for_scope 给出的
slice_start / slice_len，簇标签与熵/Δ 均在各自切片坐标系内解释。
"""
from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Literal, Optional, Tuple

import torch
import torch.nn.functional as F

from kv_cluster_ablation import resolve_slice_for_scope
from kv_cluster_cosine import (
    _get_decoder_layers,
    infer_kv_head_shape,
    project_hidden_to_k_heads,
)
from kv_cluster_viz import compute_slice_cluster_labels, get_true_kv_seq_len


def _pairwise_mean_cosine_upper_triangle(X: torch.Tensor) -> float:
    """X: [n, D]，n>=2；返回 i<j 时 cos 的均值。"""
    n = int(X.shape[0])
    if n < 2:
        return float("nan")
    Xn = F.normalize(X.float(), dim=-1, eps=1e-8)
    sim = Xn @ Xn.T
    idx = torch.triu_indices(n, n, offset=1, device=sim.device)
    return float(sim[idx[0], idx[1]].mean().item())


@torch.no_grad()
def last_hidden_to_k_mean_vec(
    model: torch.nn.Module,
    clustering_layer_idx: int,
    last_hidden: torch.Tensor,
) -> torch.Tensor:
    """最后一层 hidden [D] → 聚类层 k_proj → 各 head K，再对头维 mean → [head_dim]（与 X 同维）。"""
    layers = _get_decoder_layers(model)
    li = int(clustering_layer_idx)
    if li < 0 or li >= len(layers):
        raise ValueError(f"clustering_layer_idx={li} 越界，共 {len(layers)} 层")
    attn = layers[li].self_attn
    if not hasattr(attn, "k_proj"):
        raise ValueError(f"层 {li} 无 k_proj")
    k_proj = attn.k_proj
    n_kv, head_dim = infer_kv_head_shape(model, k_proj)
    qh = last_hidden.to(device=k_proj.weight.device, dtype=k_proj.weight.dtype)
    if qh.dim() == 1:
        qh = qh.unsqueeze(0)
    k_heads = project_hidden_to_k_heads(qh[0], k_proj, n_kv, head_dim)
    return k_heads.float().mean(dim=0).detach().cpu()


def cosine_sim_row_vs_row(a: torch.Tensor, b: torch.Tensor) -> float:
    """a, b: [D]"""
    a = F.normalize(a.float().unsqueeze(0), dim=-1)
    b = F.normalize(b.float().unsqueeze(0), dim=-1)
    return float((a * b).sum().item())


def _normalize_rollout_hidden_last(x: torch.Tensor) -> torch.Tensor:
    """[L, D] 或单 batch 的 [1, L, D] → [L, D]（CPU float）。"""
    t = x
    if t.dim() == 3:
        if int(t.shape[0]) != 1:
            raise ValueError(
                f"rollout_hidden_last 若为 3D，batch 维须为 1，当前 shape={tuple(t.shape)}"
            )
        t = t.squeeze(0)
    if t.dim() != 2:
        raise ValueError(f"rollout_hidden_last 须为 [L, D] 或 [1, L, D]，当前 dim={t.dim()} shape={tuple(t.shape)}")
    return t.float().cpu()


@torch.no_grad()
def compute_kv_cluster_metrics(
    *,
    past_kv: Any,
    model: torch.nn.Module,
    segment_ends: Tuple[int, int, int],
    latent_steps: int,
    ablation_scope: Literal["refiner", "critic"],
    n_clusters: int,
    n_iter: int = 20,
    seed: int = 42,
    layer_idx: int = -1,
    last_hidden: Optional[torch.Tensor] = None,
    rollout_hidden_last: Optional[torch.Tensor] = None,
    entropy_per_pos_global: Optional[torch.Tensor] = None,
    answer_ref: Literal["last_hidden_k", "last_slice_token_k"] = "last_hidden_k",
) -> Dict[str, Any]:
    """
    轨迹指标 **仅** 使用传入的 rollout_hidden_last / entropy_per_pos_global（按全局位置索引），
    **不** 再调用 model(input_ids=...) 或 pad 整段做假 forward。

    rollout_hidden_last: 可选 [L, D] 或 [1, L, D]，与真实 KV 序列 **全局位置** 对齐的最后一层 hidden。
    entropy_per_pos_global: 可选 [L]，同上全局坐标下的每步预测熵。
    二者同时提供、彼此等长且 L==get_true_kv_seq_len(past_kv) 时，计算簇内 mean_entropy 与 mean_hidden_l2_delta；否则为 None。

    同一对 (H, E) 可先后传入 ablation_scope=\"refiner\" 与 \"critic\"（例如 kv_cluster_ablation_scope=both）：
    两次调用仅通过 resolve_slice_for_scope 切不同 [slice_start, slice_start+slice_len)。
    """
    seq_len = get_true_kv_seq_len(past_kv)
    have_traj = False
    H: Optional[torch.Tensor] = None
    E: Optional[torch.Tensor] = None
    if rollout_hidden_last is not None and entropy_per_pos_global is not None:
        H = _normalize_rollout_hidden_last(rollout_hidden_last)
        E = entropy_per_pos_global.float().cpu().flatten()
        if int(H.shape[0]) != int(E.numel()):
            raise ValueError(
                f"rollout_hidden_last 长度 {H.shape[0]} 与 entropy_per_pos_global 长度 {E.numel()} 不一致"
            )
        if H.shape[0] == seq_len and E.numel() == seq_len:
            have_traj = True
        else:
            warnings.warn(
                f"[kv_cluster_extra_metrics] rollout 长度 H={H.shape[0]} E={E.numel()} 与 seq_len={seq_len} 不一致，"
                "跳过熵与 hidden Δ（仍计算 K 一致性与 AnswerSim）。",
                UserWarning,
                stacklevel=2,
            )

    sl_start, sl_len = resolve_slice_for_scope(segment_ends, seq_len, latent_steps, ablation_scope)
    labels, slice_start, slice_len, li, X = compute_slice_cluster_labels(
        past_kv,
        0,
        latent_steps,
        n_clusters,
        n_iter,
        seed,
        layer_idx,
        slice_start=sl_start,
        slice_len_fixed=sl_len,
        seq_len_cap=seq_len,
    )
    k_fitted = int(labels.max().item()) + 1
    device = next(model.parameters()).device

    deltas: Optional[List[float]] = None
    ent_vec: Optional[torch.Tensor] = None
    if have_traj and H is not None and E is not None:
        ent_vec = E
        deltas = []
        for g in range(slice_start, slice_start + slice_len):
            if g <= 0:
                deltas.append(0.0)
            else:
                d = torch.norm(H[g] - H[g - 1], p=2).item()
                deltas.append(d)

    per_cluster: List[Dict[str, Any]] = []
    for cid in range(k_fitted):
        mask = labels == cid
        idxs = torch.nonzero(mask, as_tuple=False).flatten()
        n_tok = int(idxs.numel())
        row: Dict[str, Any] = {
            "cluster_id": cid,
            "num_tokens": n_tok,
            "mean_entropy": None,
            "intra_cluster_consistency_cos": None,
            "answer_similarity_cos": None,
            "mean_hidden_l2_delta": None,
        }
        if n_tok == 0:
            per_cluster.append(row)
            continue

        Xc = X[idxs].float()
        if n_tok >= 2:
            row["intra_cluster_consistency_cos"] = _pairwise_mean_cosine_upper_triangle(Xc)

        local_idx = idxs.cpu().tolist()
        if have_traj and ent_vec is not None and deltas is not None:
            ent_sel = torch.stack([ent_vec[slice_start + j] for j in local_idx])
            row["mean_entropy"] = float(ent_sel.mean().item())
            d_sel = [deltas[j] for j in local_idx]
            row["mean_hidden_l2_delta"] = float(sum(d_sel) / max(len(d_sel), 1))

        centroid = Xc.mean(dim=0).cpu()
        if answer_ref == "last_hidden_k":
            if last_hidden is None:
                row["answer_similarity_cos"] = None
            else:
                k_ans = last_hidden_to_k_mean_vec(model, li, last_hidden.to(device))
                row["answer_similarity_cos"] = cosine_sim_row_vs_row(centroid, k_ans)
        else:
            k_ans = X[-1].float().cpu()
            row["answer_similarity_cos"] = cosine_sim_row_vs_row(centroid, k_ans)

        per_cluster.append(row)

    out: Dict[str, Any] = {
        "ablation_scope": ablation_scope,
        "clustering_layer": li,
        "slice_start": slice_start,
        "slice_len": slice_len,
        "n_clusters_fitted": k_fitted,
        "answer_ref": answer_ref,
        "trajectory_metrics": have_traj,
        "per_cluster": per_cluster,
    }
    return out


def metrics_to_serializable(d: Dict[str, Any]) -> Dict[str, Any]:
    """将 float nan 等转为 JSON 友好形式。"""

    def _fix(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: _fix(v) for k, v in x.items()}
        if isinstance(x, list):
            return [_fix(v) for v in x]
        if isinstance(x, float):
            if math.isnan(x) or math.isinf(x):
                return None
            return x
        return x

    return _fix(d)
