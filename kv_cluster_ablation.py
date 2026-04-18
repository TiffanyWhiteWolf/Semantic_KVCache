"""
按语义簇剔除 KV Cache 中对应 token 位置，再跑 Judger，用于分析各簇对正确率的影响。
与 kv_cluster_viz 使用相同的切片与余弦 K-Means 设定。
"""
from __future__ import annotations

import time
import warnings
from typing import Any, Dict, List, Optional, Set, Tuple

import torch

from kv_cluster_attention import attention_stats_for_cluster
from kv_cluster_cosine import build_query_k_projections_all_layers, cosine_stats_for_cluster
from kv_cluster_viz import (
    _bhsd_swap_if_needed,
    compute_slice_cluster_labels,
    get_true_kv_seq_len,
    warn_if_kv_seq_lens_mismatch,
)

try:
    from transformers.cache_utils import Cache
except ImportError:
    Cache = None


def _judger_gen_elapsed_seconds() -> float:
    """在调用 generate_text_batch 前后成对使用：先 perf_counter，再本函数得耗时（秒）。"""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def deep_clone_past(past_kv) -> Any:
    if past_kv is None:
        return None
    if Cache is not None and isinstance(past_kv, Cache):
        legacy = past_kv.to_legacy_cache()
        new_legacy = tuple(tuple(t.clone() for t in layer) for layer in legacy)
        return past_kv.__class__.from_legacy_cache(new_legacy)
    return tuple(tuple(t.clone() for t in layer) for layer in past_kv)


def _index_select_seq(t: torch.Tensor, batch_idx: int, keep_indices: torch.Tensor) -> torch.Tensor:
    """
    在序列维上按 keep_indices 选取。支持 HF 常见 [B,H,S,D] 与 [B,H,D,S]（后者先规范再选，再还原）。
    仅支持 batch_size==1 且 batch_idx==0。
    在 CPU 上做 index_select，避免 GPU 异步下 CUDA assert 掩盖真实越界原因。
    """
    if t.dim() != 4:
        raise ValueError(f"KV 张量期望 4 维，得到 shape={tuple(t.shape)}")
    if t.shape[0] != 1 or batch_idx != 0:
        raise ValueError("prune_past_key_values 仅支持 batch_size==1 且 batch_idx==0")
    t_fix, swap = _bhsd_swap_if_needed(t)
    idx_cpu = keep_indices.detach().cpu().long()
    cur_s = int(t_fix.shape[2])
    if idx_cpu.numel() == 0:
        raise ValueError("keep_indices 为空")
    valid = (idx_cpu >= 0) & (idx_cpu < cur_s)
    if not bool(valid.all()):
        n_bad = int((~valid).sum().item())
        warnings.warn(
            f"本层序列长度 {cur_s}：从 keep 中丢弃 {n_bad} 个越界索引（防御性兜底，语义可能不一致）。",
            UserWarning,
            stacklevel=2,
        )
        idx_cpu = idx_cpu[valid]
        if idx_cpu.numel() == 0:
            raise ValueError("防御性裁剪后 keep_indices 为空")
    # 必须在 4D [B,H,S,D] 上对 dim=2（序列维）index_select。
    # 若先 t_fix[batch_idx] 得到 3D [H,S,D]，则 dim=2 会变成沿 head_dim 选，索引值常大于 D 而越界。
    row4 = torch.index_select(t_fix.cpu(), dim=2, index=idx_cpu).to(device=t.device, dtype=t.dtype)
    out = row4[batch_idx : batch_idx + 1]
    if swap:
        out = out.transpose(2, 3).contiguous()
    return out


def prune_past_key_values(past_kv, batch_idx: int, keep_indices: torch.Tensor) -> Any:
    """仅修改 batch_idx 对应样本的序列长度；其它 batch 行不变（ablation 仅支持 B=1）。"""
    if keep_indices.numel() == 0:
        raise ValueError("prune 后 KV 序列为空，无法解码")
    keep_indices = keep_indices.long()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    if Cache is not None and isinstance(past_kv, Cache):
        legacy = past_kv.to_legacy_cache()
        new_legacy = tuple(
            tuple(_index_select_seq(t, batch_idx, keep_indices) for t in layer)
            for layer in legacy
        )
        return past_kv.__class__.from_legacy_cache(new_legacy)
    return tuple(
        tuple(_index_select_seq(t, batch_idx, keep_indices) for t in layer)
        for layer in past_kv
    )


def build_keep_indices_removing_cluster(
    slice_start: int,
    slice_len: int,
    labels: torch.Tensor,
    cluster_id: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """
    去掉「切片 [slice_start : slice_start+slice_len) 内、簇 id == cluster_id」的位置；
    切片之前与之后（例如 critic 消融时保留 refiner 段）全部保留。
    """
    slice_end = slice_start + slice_len
    keep: List[int] = []
    for p in range(slice_start):
        keep.append(p)
    for i in range(slice_len):
        if int(labels[i].item()) != cluster_id:
            keep.append(slice_start + i)
    for p in range(slice_end, seq_len):
        keep.append(p)
    return torch.tensor(keep, dtype=torch.long, device=device)


def build_keep_indices_removing_clusters(
    slice_start: int,
    slice_len: int,
    labels: torch.Tensor,
    remove_cluster_ids: Set[int],
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """
    去掉切片 [slice_start : slice_start+slice_len) 内、簇 id 属于 remove_cluster_ids 的所有位置；
    切片外位置全部保留。
    """
    slice_end = slice_start + slice_len
    keep: List[int] = []
    for p in range(slice_start):
        keep.append(p)
    for i in range(slice_len):
        cid = int(labels[i].item())
        if cid not in remove_cluster_ids:
            keep.append(slice_start + i)
    for p in range(slice_end, seq_len):
        keep.append(p)
    return torch.tensor(keep, dtype=torch.long, device=device)


def clusters_token_timesteps_1based(
    labels: torch.Tensor,
    slice_start: int,
    slice_len: int,
    k_fitted: int,
) -> List[List[int]]:
    """
    每个簇对应的全局「时间步」列表（1-based，与完整 KV 前缀中第几个 token 一致；第 1 个位置为 1）。
    返回长度为 k_fitted 的列表，下标 k 为簇 id k，内层为升序全局位置。
    """
    out: List[List[int]] = []
    for cluster_id in range(k_fitted):
        pos: List[int] = []
        for i in range(slice_len):
            if int(labels[i].item()) == cluster_id:
                pos.append(slice_start + i + 1)
        out.append(pos)
    return out


def resolve_slice_for_scope(
    segment_ends: Tuple[int, int, int],
    seq_len: int,
    latent_steps: int,
    scope: str,
) -> Tuple[int, int]:
    """
    segment_ends = (planner_end, critic_end, total_len)，即三段 [0,e0), [e0,e1), [e1,e2)。
    在 critic / refiner 各自段内取末尾 latent_steps 作为聚类切片。
    """
    e0, e1, e2 = segment_ends
    if e2 != seq_len:
        raise ValueError(
            f"kv 段边界与当前 cache 不一致: e2={e2} seq_len={seq_len}（请关闭 sequential_info_only 与 latent_only 以保留完整 KV）"
        )
    if scope == "refiner":
        a0, a1 = e1, e2
    elif scope == "critic":
        a0, a1 = e0, e1
    else:
        raise ValueError(f"未知 ablation_scope: {scope}")
    agent_len = a1 - a0
    if agent_len <= 0:
        raise ValueError(f"{scope} 段为空")
    if latent_steps <= 0:
        raise ValueError("latent_steps 必须 > 0")
    sl = min(latent_steps, agent_len)
    start = a1 - sl
    return start, sl


def run_kv_cluster_ablation_judger(
    model,
    judger_ids: torch.Tensor,
    judger_mask: torch.Tensor,
    past_kv,
    *,
    latent_steps: int,
    args,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    ablation_scope: str,
    segment_ends: Tuple[int, int, int],
    query_hidden: Optional[torch.Tensor] = None,
    attentions_last_step: Optional[Tuple[torch.Tensor, ...]] = None,
) -> Dict[str, Any]:
    """
    batch 必须为 1。在指定 scope（critic 或 refiner 段末尾 latent 子段）上聚类后，按簇删 KV 再跑 Judger。

    segment_ends: (planner_end, critic_end, total_len)，须在完整累积 KV 下记录。
    query_hidden: 可选，[hidden_dim]。开启 kv_cluster_cosine_sim 时必须传入：对 refiner 消融为 Refiner
    latent 推理结束时的最后一层 hidden；对 critic 消融为 Critic 结束时的 hidden（与 Judger decode 无关）。
    attentions_last_step: 可选，各层 [B,H,Lq,Lk]。开启 kv_cluster_attn_score 时必须传入：对应 scope 下
    该 agent 在 generate_latent_batch 最后一格 latent 步前向的 output_attentions（非 Judger 前缀前向）。
    """
    if judger_ids.shape[0] != 1:
        raise ValueError("kv_cluster_ablation 仅支持 batch_size==1")
    if past_kv is None:
        raise ValueError("kv_cluster_ablation 需要非空的 past_key_values（请设置 latent_steps>0）")

    n_clusters = int(getattr(args, "kv_cluster_n", 8))
    n_iter = int(getattr(args, "kv_cluster_niter", 20))
    layer_idx = int(getattr(args, "kv_cluster_layer", -1))
    seed = int(getattr(args, "seed", 42))

    warn_if_kv_seq_lens_mismatch(past_kv)
    # 与 segment_ends、各层 prune 共用：各层规范后取 min(S)
    seq_len = get_true_kv_seq_len(past_kv)
    sl_start, sl_len = resolve_slice_for_scope(segment_ends, seq_len, latent_steps, ablation_scope)

    labels, slice_start, slice_len, li, _X = compute_slice_cluster_labels(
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
    device = judger_ids.device

    k_fitted = int(labels.max().item()) + 1
    clusters_ts = clusters_token_timesteps_1based(labels, slice_start, slice_len, k_fitted)

    do_cos = bool(getattr(args, "kv_cluster_cosine_sim", False))
    do_attn = bool(getattr(args, "kv_cluster_attn_score", False))
    if do_cos and do_attn:
        raise ValueError("kv_cluster_cosine_sim 与 kv_cluster_attn_score 互斥，请只开启其一。")
    if do_cos and query_hidden is None:
        raise ValueError(
            "kv_cluster_cosine_sim 需要 query_hidden：请在对应 agent（Refiner/Critic）latent 推理结束时传入最后一层 hidden，"
            "而非 Judger 解码后的 hidden。"
        )
    if do_attn and attentions_last_step is None:
        raise ValueError(
            "kv_cluster_attn_score 需要 attentions_last_step：请传入对应 agent（Refiner/Critic）在 "
            "generate_latent_batch 最后一格 latent 步前向的 output_attentions，而非 Judger 前缀前向。"
        )

    attn_cache: Optional[Tuple[torch.Tensor, ...]] = None
    if do_attn:
        attn_cache = attentions_last_step
        if attn_cache and len(attn_cache) > 0:
            lk0 = int(attn_cache[0].shape[3])
            if lk0 != int(seq_len):
                warnings.warn(
                    f"注意力矩阵 key 长度 Lk={lk0} 与 get_true_kv_seq_len={seq_len} 不一致，簇位置对齐请谨慎解读。",
                    UserWarning,
                    stacklevel=2,
                )

    past_full = deep_clone_past(past_kv)
    _t0 = time.perf_counter()
    gen_base, _ = model.generate_text_batch(
        judger_ids,
        judger_mask,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        past_key_values=past_full,
    )
    baseline_judger_seconds = _judger_gen_elapsed_seconds() - _t0
    baseline_text = gen_base[0].strip()
    qk_by_layer = None
    if do_cos:
        qk_by_layer = build_query_k_projections_all_layers(query_hidden, model.model)

    per_cluster: List[Dict[str, Any]] = []
    for cluster_id in range(k_fitted):
        n_remove = int((labels == cluster_id).sum().item())
        if n_remove == 0:
            row_pc: Dict[str, Any] = {
                "cluster_id": cluster_id,
                "num_tokens_removed": 0,
                "skipped": True,
                "text": baseline_text,
                "token_timesteps_1based": clusters_ts[cluster_id],
                "judger_gen_seconds": None,
            }
            if do_cos:
                row_pc["k_cosine_mean"] = None
                row_pc["k_cosine_max"] = None
            if do_attn:
                row_pc["k_attn_mean"] = None
                row_pc["k_attn_max"] = None
            per_cluster.append(row_pc)
            continue
        keep_idx = build_keep_indices_removing_cluster(
            slice_start, slice_len, labels, cluster_id, seq_len, device
        )
        past_pruned = prune_past_key_values(deep_clone_past(past_kv), 0, keep_idx)
        _t0 = time.perf_counter()
        gen_c, _ = model.generate_text_batch(
            judger_ids,
            judger_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            past_key_values=past_pruned,
        )
        judger_gen_seconds = _judger_gen_elapsed_seconds() - _t0
        row_pc = {
            "cluster_id": cluster_id,
            "num_tokens_removed": n_remove,
            "skipped": False,
            "text": gen_c[0].strip(),
            "token_timesteps_1based": clusters_ts[cluster_id],
            "judger_gen_seconds": float(judger_gen_seconds),
        }
        if do_cos and qk_by_layer is not None:
            cos_d = cosine_stats_for_cluster(
                past_kv,
                model=model.model,
                qk_by_layer=qk_by_layer,
                labels=labels,
                cluster_id=cluster_id,
                slice_start=slice_start,
            )
            row_pc.update(cos_d)
        if do_attn and attn_cache is not None:
            attn_d = attention_stats_for_cluster(
                attn_cache,
                labels=labels,
                cluster_id=cluster_id,
                slice_start=slice_start,
            )
            row_pc.update(attn_d)
        per_cluster.append(row_pc)

    e0, e1, e2 = segment_ends
    out: Dict[str, Any] = {
        "ablation_scope": ablation_scope,
        "segment_ends": {"planner_end": e0, "critic_end": e1, "total_len": e2},
        "clustering_layer": li,
        "slice_start": slice_start,
        "slice_len": slice_len,
        # 与 per_cluster / 消融 prune 使用同一次 compute_slice_cluster_labels 结果；采集训练数据时必须复用，禁止二次聚类。
        "slice_labels": labels.detach().cpu().contiguous(),
        "n_clusters_requested": n_clusters,
        "n_clusters_fitted": k_fitted,
        "baseline_text": baseline_text,
        "baseline_judger_seconds": float(baseline_judger_seconds),
        "per_cluster": per_cluster,
        "clusters_token_timesteps_1based": clusters_ts,
    }
    if do_cos:
        out["k_cosine_num_layers"] = len(qk_by_layer) if qk_by_layer is not None else 0
        out["k_cosine_agg"] = "mean_over_layers"
        out["k_cosine_query_source"] = f"latent_after_{ablation_scope}"
    if do_attn:
        out["k_attn_num_layers"] = len(attn_cache) if attn_cache is not None else 0
        out["k_attn_agg"] = "mean_over_layers"
        out["k_attn_query"] = f"last_latent_step_{ablation_scope}_to_prefix_keys"

    _seg: List[str] = []
    for pc in per_cluster:
        j = pc.get("judger_gen_seconds")
        if j is None:
            _seg.append(f"c{pc['cluster_id']}=—")
        else:
            _seg.append(f"c{pc['cluster_id']}={float(j):.3f}s")
    print(
        f"[kv_cluster_ablation] scope={ablation_scope} baseline_judger={baseline_judger_seconds:.3f}s | "
        + ", ".join(_seg)
    )
    return out


def run_kv_cluster_ablation_both(
    model,
    judger_ids: torch.Tensor,
    judger_mask: torch.Tensor,
    past_kv,
    *,
    latent_steps: int,
    args,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    segment_ends: Tuple[int, int, int],
    query_hidden_refiner: Optional[torch.Tensor] = None,
    query_hidden_critic: Optional[torch.Tensor] = None,
    attentions_last_step_refiner: Optional[Tuple[torch.Tensor, ...]] = None,
    attentions_last_step_critic: Optional[Tuple[torch.Tensor, ...]] = None,
) -> Dict[str, Any]:
    r = run_kv_cluster_ablation_judger(
        model,
        judger_ids,
        judger_mask,
        past_kv,
        latent_steps=latent_steps,
        args=args,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        ablation_scope="refiner",
        segment_ends=segment_ends,
        query_hidden=query_hidden_refiner,
        attentions_last_step=attentions_last_step_refiner,
    )
    c = run_kv_cluster_ablation_judger(
        model,
        judger_ids,
        judger_mask,
        past_kv,
        latent_steps=latent_steps,
        args=args,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        ablation_scope="critic",
        segment_ends=segment_ends,
        query_hidden=query_hidden_critic,
        attentions_last_step=attentions_last_step_critic,
    )
    return {"ablation_mode": "both", "refiner": r, "critic": c}
