"""
聚类后，用指定 scope 对应 agent 的 attentions 计算每簇分数：
- Transformer 层：默认取「最后 attn_layers_last_k 层」，在层维上做算术平均（与 kv_cluster_attention 一致）。
- Latent 步：默认仅用「最后一格 latent 步」的 output_attentions；若 --latent_attn_aggregate_steps N>1，
  则对最后 min(N, latent_steps) 个 latent 步各自算簇分数，再在步维上算术平均（见 models 中
  _last_latent_attentions_latent_steps 与 attention_stats_for_cluster_averaged_latent_steps）。

按该均值从低到高得到簇顺序后，与 kv_cluster_ablation 逐簇删法一致：**每次只删一个簇**——先跑 baseline（不删），
再第 1 次只删分数最低簇、第 2 次只删分数倒数第二低的簇、第 3 次只删倒数第三低……各自独立跑 Judger，
用 method._score_item 与 gold 对比并汇总正确率（不是「第 k 次删掉最低的 k 个」的累积删法）。

用法（在 LatentMAS 目录下）：
  python kv_cluster_cumulative_attn_ablation.py --model_name Qwen/Qwen3-4B --task gsm8k --max_samples 20 \\
    --ablation_scope refiner --device cuda --latent_attn_aggregate_steps 4

需要 HF 路径、latent_steps>0、关闭 sequential_info_only/latent_only；
模型须能返回 output_attentions（必要时 attn_implementation=eager）。
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional

import torch

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from kv_cluster_ablation import (
    build_keep_indices_removing_clusters,
    deep_clone_past,
    prune_past_key_values,
    resolve_slice_for_scope,
)
from kv_cluster_attention import (
    attention_stats_for_cluster,
    attention_stats_for_cluster_averaged_latent_steps,
)
from kv_cluster_viz import compute_slice_cluster_labels, get_true_kv_seq_len, warn_if_kv_seq_lens_mismatch
from methods.latent_mas import LatentMASMethod
from models import ModelWrapper
from train.collect_kv_cluster_data import _build_args_ns, _load_dataset
from utils import auto_device, set_seed


def _scope_to_attn_agent_name(scope: str) -> str:
    if scope == "refiner":
        return "Refiner"
    if scope == "critic":
        return "Critic"
    raise ValueError(f"未知 ablation_scope: {scope}")


def cluster_ids_sorted_by_attn(
    *,
    attentions_last: Tuple[torch.Tensor, ...],
    attentions_latent_steps: Optional[List[Tuple[torch.Tensor, ...]]],
    labels: torch.Tensor,
    slice_start: int,
    k_fitted: int,
    attn_layers_last_k: int,
) -> List[int]:
    """
    按每簇 k_attn_mean 升序（空簇 +inf）。

    - 若 attentions_latent_steps 非空：对多个 latent 步用 attention_stats_for_cluster_averaged_latent_steps
     （每步内部仍只对最后 attn_layers_last_k 个 Transformer 层平均）。
    - 否则：仅用最后一格 latent 步的 attentions_last，先截取最后 attn_layers_last_k 层再
      attention_stats_for_cluster（与旧版「最后 4 层」一致）。
    """
    scored: List[Tuple[float, int]] = []
    use_multi = bool(attentions_latent_steps and len(attentions_latent_steps) > 0)
    for cid in range(k_fitted):
        n_tok = int((labels == cid).sum().item())
        if n_tok == 0:
            scored.append((float("inf"), cid))
            continue
        if use_multi:
            d = attention_stats_for_cluster_averaged_latent_steps(
                attentions_latent_steps,
                labels=labels,
                cluster_id=cid,
                slice_start=slice_start,
                layers_last_k=attn_layers_last_k,
            )
            scored.append((float(d["k_attn_mean"]), cid))
        else:
            n_layer = len(attentions_last)
            if n_layer == 0:
                raise ValueError("attentions 为空")
            take = min(attn_layers_last_k, n_layer)
            attn_sub = tuple(attentions_last[-take:])
            d = attention_stats_for_cluster(
                attn_sub,
                labels=labels,
                cluster_id=cid,
                slice_start=slice_start,
            )
            scored.append((float(d["k_attn_mean"]), cid))
    scored.sort(key=lambda x: (x[0], x[1]))
    return [c for _, c in scored]


def run_cumulative_ablation_one_sample(
    method: LatentMASMethod,
    item: Dict,
    *,
    args: argparse.Namespace,
    raw: argparse.Namespace,
) -> Tuple[List[bool], int]:
    """
    返回 (每一步是否正确, k_fitted)。长度 k_fitted + 1：
    - m=0：baseline，不删簇；
    - m>=1：只删「注意力排名第 m 低」的那一个簇（即 order[m-1]，最低=1，次低=2，…）。
    """
    scope = args.ablation_scope
    attn_name = _scope_to_attn_agent_name(scope)

    st = method.accumulate_kv_until_judger_with_attentions([item], attn_agent_name=attn_name)
    past = st["past_kv"]
    seg = st["segment_ends"]
    judger_ids = st["judger_ids"]
    judger_mask = st["judger_mask"]
    attentions = st["attentions_last_step"]
    attentions_latent_steps = st.get("attentions_latent_steps")

    if attentions is None or len(attentions) == 0:
        raise RuntimeError(
            f"未捕获到 {attn_name} 的 attentions（请确认该 agent 存在且模型返回 output_attentions）"
        )

    warn_if_kv_seq_lens_mismatch(past)
    seq_len = get_true_kv_seq_len(past)
    sl_start, sl_len = resolve_slice_for_scope(seg, seq_len, args.latent_steps, scope)

    if sl_len < args.min_slice_tokens:
        raise ValueError(f"切片过短 sl_len={sl_len} < min_slice_tokens={args.min_slice_tokens}")

    labels, slice_start, slice_len, _li, _X = compute_slice_cluster_labels(
        past,
        0,
        args.latent_steps,
        args.kv_cluster_n,
        args.kv_cluster_niter,
        args.seed,
        args.kv_cluster_layer,
        slice_start=sl_start,
        slice_len_fixed=sl_len,
        seq_len_cap=seq_len,
    )
    k_fitted = int(labels.max().item()) + 1

    order = cluster_ids_sorted_by_attn(
        attentions_last=attentions,
        attentions_latent_steps=attentions_latent_steps,
        labels=labels,
        slice_start=slice_start,
        k_fitted=k_fitted,
        attn_layers_last_k=int(args.attn_layers_last_k),
    )
    device = judger_ids.device

    correct_flags: List[bool] = []
    for m in range(0, k_fitted + 1):
        if m == 0:
            past_use = deep_clone_past(past)
        else:
            # 与 kv_cluster_ablation 单簇删一致：第 m 次仅删注意力第 m 低的簇（order 已按分数升序）
            remove_ids: Set[int] = {order[m - 1]}
            keep_idx = build_keep_indices_removing_clusters(
                slice_start, slice_len, labels, remove_ids, seq_len, device
            )
            past_use = prune_past_key_values(deep_clone_past(past), 0, keep_idx)

        gen, _ = method.model.generate_text_batch(
            judger_ids,
            judger_mask,
            max_new_tokens=args.judger_max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            past_key_values=past_use,
        )
        text = gen[0].strip()
        _pred, ok, _err = method._score_item(item, text, question_idx=0)
        correct_flags.append(bool(ok))

    return correct_flags, k_fitted


def main() -> None:
    p = argparse.ArgumentParser(
        description="按注意力排序后逐簇单次删除（第 k 次只删第 k 低分簇）+ baseline，与 kv_cluster_ablation 单簇消融一致"
    )
    p.add_argument("--model_name", type=str, default="Qwen/Qwen3-4B")
    p.add_argument("--task", type=str, default="gsm8k")
    p.add_argument("--triviaqa_subset", type=str, default="rc.nocontext")
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--start_index", type=int, default=0)
    p.add_argument("--end_index", type=int, default=None)
    p.add_argument("--max_samples", type=int, default=20)
    p.add_argument("--latent_steps", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--judger_max_new_tokens", type=int, default=512)
    p.add_argument("--prompt", type=str, choices=["sequential", "hierarchical"], default="sequential")
    p.add_argument("--kv_cluster_n", type=int, default=8)
    p.add_argument("--kv_cluster_niter", type=int, default=20)
    p.add_argument("--kv_cluster_layer", type=int, default=-1)
    p.add_argument("--ablation_scope", type=str, choices=["refiner", "critic"], default="refiner")
    p.add_argument("--min_slice_tokens", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--device2", type=str, default="cuda:1")
    p.add_argument(
        "--attn_implementation",
        type=str,
        default="eager",
        help="建议 eager 以拿到 attentions；sdpa/flash 可能无 attentions",
    )
    p.add_argument(
        "--attn_layers_last_k",
        type=int,
        default=4,
        metavar="K",
        help="每个 latent 步的 attentions 只取 Transformer 最后 K 层再在层维上平均（默认 4）",
    )
    p.add_argument(
        "--latent_attn_aggregate_steps",
        type=int,
        default=1,
        metavar="N",
        help=">1 时对最后 min(N, latent_steps) 个 latent 步的簇分数再平均；1 表示仅用最后一格 latent 步",
    )
    args = p.parse_args()

    set_seed(args.seed)
    raw = _build_args_ns(args)
    raw.latent_steps = args.latent_steps
    raw.prompt = args.prompt
    raw.kv_cluster_n = args.kv_cluster_n
    raw.kv_cluster_niter = args.kv_cluster_niter
    raw.kv_cluster_layer = args.kv_cluster_layer
    raw.kv_cluster_ablation_scope = args.ablation_scope
    raw.kv_cluster_ablation = True
    raw.generate_bs = 1
    raw.attn_implementation = args.attn_implementation
    raw.latent_attn_aggregate_steps = max(1, int(args.latent_attn_aggregate_steps))

    device = auto_device(args.device)
    model = ModelWrapper(args.model_name, device, use_vllm=False, args=raw)
    method = LatentMASMethod(
        model,
        latent_steps=args.latent_steps,
        judger_max_new_tokens=args.judger_max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        generate_bs=1,
        args=raw,
    )

    full_ds = _load_dataset(args.task, args.split, triviaqa_subset=args.triviaqa_subset)
    n_all = len(full_ds)
    start = max(0, int(args.start_index))
    if start >= n_all:
        print(f"[error] start_index={start} >= len(dataset)={n_all}", file=sys.stderr)
        raise SystemExit(2)

    if args.end_index is not None:
        end = min(int(args.end_index), n_all)
        window = full_ds[start:end]
    else:
        take = args.max_samples if args.max_samples > 0 else n_all - start
        window = full_ds[start : start + min(take, n_all - start)]

    # m=0 baseline；m>=1 表示「只删第 m 低分簇」的 (正确数, 样本数)
    agg: Dict[int, List[int]] = defaultdict(lambda: [0, 0])

    for local_i, item in enumerate(window):
        source_index = start + local_i
        try:
            flags, k_fit = run_cumulative_ablation_one_sample(method, item, args=args, raw=raw)
        except Exception as e:
            print(f"[skip] source_index={source_index} err={e!r}")
            continue
        for m, ok in enumerate(flags):
            agg[m][1] += 1
            if ok:
                agg[m][0] += 1
        base_ok = flags[0] if flags else False
        print(
            f"[sample] source_index={source_index} k_fitted={k_fit} baseline_ok={base_ok} "
            f"correct[baseline,删第1低,…,删第{k_fit}低]={flags}"
        )

    if not agg:
        print("[done] 无成功样本，无法汇总正确率")
        return

    max_m = max(agg.keys())
    print(
        f"\n======== 单次删簇消融正确率（与 kv_cluster_ablation 一致：每次只删一个簇；"
        f"层：最后 {args.attn_layers_last_k} 层；"
        f"latent：{'最后 ' + str(args.latent_attn_aggregate_steps) + ' 步平均' if args.latent_attn_aggregate_steps > 1 else '仅最后 1 格'}）========"
    )
    for m in range(0, max_m + 1):
        c, t = agg[m]
        acc = c / t if t else 0.0
        if m == 0:
            label = "baseline（不删簇）"
        else:
            label = f"只删注意力第 {m} 低（倒数第 {m} 低）的那一簇"
        print(f"  m={m:3d}  {label:40s}  正确 {c}/{t}  acc={acc:.4f}")


if __name__ == "__main__":
    main()
