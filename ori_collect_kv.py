"""
使用 HuggingFace Qwen（如 Qwen3-4B）跑 LatentMAS 前缀 KV，再调用 kv_cluster_ablation 逐簇删 KV + Judger，
按 training_plan.md 三分类规则生成训练 shard（cluster_ks + labels），写入 LatentMAS/data/。

示例：
  cd LatentMAS
  python train/collect_kv_cluster_data.py --model_name Qwen/Qwen3-4B --task gsm8k --split test \\
    --max_samples 100 --data_out_dir data --latent_steps 80 --kv_cluster_n 20 --ablation_scope refiner \\
    --device cuda
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from data import (
    load_apps,
    load_gpqa_diamond,
    load_gsm8k,
    load_humanevalplus,
    load_kodcode,
    load_math,
    load_mbppplus,
    load_medqa,
    load_strategyqa,
    load_triviaqa,
)
from kv_cluster_ablation import resolve_slice_for_scope, run_kv_cluster_ablation_judger
from kv_cluster_viz import (
    _bhsd_swap_if_needed,
    _layer_key,
    compute_slice_cluster_labels,
    get_true_kv_seq_len,
)
from methods.latent_mas import LatentMASMethod
from models import ModelWrapper
from train.kv_extract import extract_cluster_k, global_indices_for_cluster
from train.utils import assign_label
from utils import auto_device, set_seed


def _load_dataset(
    task: str,
    split: str,
    *,
    triviaqa_subset: str = "rc.nocontext",
) -> List[Dict[str, Any]]:
    if task == "gsm8k":
        return list(load_gsm8k(split=split))
    if task == "gpqa":
        return list(load_gpqa_diamond(split=split))
    if task == "mbppplus":
        return list(load_mbppplus(split=split))
    if task == "humanevalplus":
        return list(load_humanevalplus(split=split))
    if task == "medqa":
        return list(load_medqa(split=split))
    if task == "kodcode":
        return list(load_kodcode(split=split))
    if task == "math":
        return list(load_math(split=split))
    if task == "triviaqa":
        return list(load_triviaqa(split=split, subset=triviaqa_subset))
    if task == "strategyqa":
        return list(load_strategyqa(split=split))
    if task == "apps":
        return list(load_apps(split=split))
    raise ValueError(
        f"不支持 task={task}，请使用 gsm8k / gpqa / mbppplus / humanevalplus / medqa / "
        "kodcode / math / triviaqa / strategyqa / apps / arc_*"
    )


def _build_args_ns(ns: argparse.Namespace) -> argparse.Namespace:
    """补齐 LatentMASMethod / ModelWrapper 需要的字段。"""
    d = vars(ns).copy()
    for k, v in {
        "method": "latent_mas",
        "kv_cluster_viz": False,
        "kv_cluster_cosine_sim": False,
        "kv_cluster_attn_score": False,
        "kv_cluster_extra_metrics": False,
        "sequential_info_only": False,
        "latent_only": False,
        "think": False,
        "latent_space_realign": False,
        "use_second_HF_model": False,
        "enable_prefix_caching": False,
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": 0.9,
        "device2": getattr(ns, "device2", "cuda:1"),
        "max_new_tokens": getattr(ns, "judger_max_new_tokens", 512),
        "task": ns.task,
        "attn_implementation": getattr(ns, "attn_implementation", "auto"),
    }.items():
        if k not in d:
            d[k] = v
    return argparse.Namespace(**d)


def _pad_to_k(
    cluster_ks: List[torch.Tensor],
    labels: List[int],
    k_target: int,
    feat_dim: int,
) -> Tuple[List[torch.Tensor], List[int]]:
    while len(cluster_ks) < k_target:
        cluster_ks.append(torch.zeros(1, feat_dim, dtype=torch.float32))
        labels.append(1)
    return cluster_ks[:k_target], labels[:k_target]


def main() -> None:
    p = argparse.ArgumentParser(description="KV 簇分类训练数据采集（LatentMAS + 簇消融）")
    p.add_argument("--model_name", type=str, default="Qwen/Qwen3-4B")
    p.add_argument("--task", type=str, default="gsm8k")
    p.add_argument(
        "--triviaqa_subset",
        type=str,
        default="rc.nocontext",
        help="仅 task=triviaqa：mandarjoshi/trivia_qa 的 subset（如 rc.nocontext、unfiltered.nocontext）",
    )
    p.add_argument("--split", type=str, default="train")
    p.add_argument("--max_samples", type=int, default=50)
    p.add_argument(
        "--start_id",
        type=int,
        default=0,
        help="从任务数据集中该下标开始处理（含，0 起算）",
    )
    p.add_argument(
        "--end_id",
        type=int,
        default=None,
        help="处理到该下标为止（不含）；省略则一直到数据集末尾",
    )
    p.add_argument("--data_out_dir", type=str, default=str(_ROOT / "data"))
    p.add_argument("--shard_size", type=int, default=500, help="每个 shard_*.pt 最多多少条")
    p.add_argument("--meta_name", type=str, default="kv_cluster_train_meta.jsonl")
    p.add_argument("--latent_steps", type=int, default=80)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--judger_max_new_tokens", type=int, default=512)
    p.add_argument("--prompt", type=str, choices=["sequential", "hierarchical"], default="sequential")
    p.add_argument("--kv_cluster_n", type=int, default=20)
    p.add_argument("--kv_cluster_niter", type=int, default=20)
    p.add_argument("--kv_cluster_layer", type=int, default=-1)
    p.add_argument("--ablation_scope", type=str, choices=["refiner", "critic"], default="refiner")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--neutral_keep_prob", type=float, default=0.5, help="全中性且 baseline 正确时保留概率（plan 3.4）")
    p.add_argument("--min_slice_tokens", type=int, default=20, help="聚类切片 token 数不足则跳过")
    args = p.parse_args()
    if args.start_id < 0:
        print("[error] --start_id 须 >= 0", file=sys.stderr)
        raise SystemExit(2)
    set_seed(args.seed)
    random.seed(args.seed)

    data_out = Path(args.data_out_dir)
    data_out.mkdir(parents=True, exist_ok=True)
    meta_path = data_out / args.meta_name

    raw = _build_args_ns(args)
    raw.latent_steps = args.latent_steps
    raw.prompt = args.prompt
    raw.kv_cluster_n = args.kv_cluster_n
    raw.kv_cluster_niter = args.kv_cluster_niter
    raw.kv_cluster_layer = args.kv_cluster_layer
    raw.kv_cluster_ablation_scope = args.ablation_scope
    raw.kv_cluster_ablation = True
    raw.generate_bs = 1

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

    full_ds = _load_dataset(
        args.task,
        args.split,
        triviaqa_subset=args.triviaqa_subset,
    )
    n_full = len(full_ds)
    end = n_full if args.end_id is None else args.end_id
    if end < args.start_id:
        print(
            f"[error] 区间无效：start_id={args.start_id}、end_id={end}（要求 start_id <= end_id）",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if args.start_id > n_full:
        print(
            f"[error] start_id={args.start_id} 超出数据集长度 {n_full}",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if end > n_full:
        print(
            f"[warn] end_id={end} 超过数据集长度 {n_full}，已截断为 {n_full}",
            file=sys.stderr,
        )
        end = n_full
    dataset = full_ds[args.start_id:end]
    if args.max_samples > 0:
        dataset = dataset[: args.max_samples]
    print(
        f"[data] 全量 {n_full} 条，使用区间 [{args.start_id}, {end}) 共 {end - args.start_id} 条"
        + (f"，再截断为前 {args.max_samples} 条" if args.max_samples > 0 else "")
        + f"，实际处理 {len(dataset)} 条"
    )

    existing_shards = sorted(data_out.glob("shard_*.pt"))
    shard_idx = len(existing_shards)
    buf: List[Dict[str, Any]] = []
    global_qid = 0
    if meta_path.is_file():
        with meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    j = json.loads(line)
                    global_qid = max(global_qid, int(j.get("question_id", -1)) + 1)
                except json.JSONDecodeError:
                    pass

    def flush_shard() -> None:
        nonlocal shard_idx, buf
        if not buf:
            return
        path = data_out / f"shard_{shard_idx:04d}.pt"
        torch.save(buf, path)
        print(f"[save] {path} ({len(buf)} 条)")
        shard_idx += 1
        buf = []

    layer_idx = args.kv_cluster_layer
    k_target = args.kv_cluster_n

    for item in dataset:
        try:
            st = method.accumulate_kv_until_judger([item])
            past = st["past_kv"]
            seg = st["segment_ends"]
            ji = st["judger_ids"]
            jm = st["judger_mask"]
            seq_len = int(get_true_kv_seq_len(past))
            sl0, sl_len = resolve_slice_for_scope(seg, seq_len, args.latent_steps, args.ablation_scope)
            if sl_len < args.min_slice_tokens:
                print(f"[skip] question_id={global_qid} 切片过短 sl_len={sl_len}")
                global_qid += 1
                continue

            ab = run_kv_cluster_ablation_judger(
                method.model,
                ji,
                jm,
                past,
                latent_steps=args.latent_steps,
                args=raw,
                max_new_tokens=args.judger_max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                ablation_scope=args.ablation_scope,
                segment_ends=seg,
                query_hidden=None,
                attentions_last_step=None,
            )
            baseline_text = ab["baseline_text"]
            _, ok_base, _ = method._score_item(item, baseline_text, question_idx=0)

            labels_t, slice_start, slice_len, li, _ = compute_slice_cluster_labels(
                past,
                0,
                args.latent_steps,
                args.kv_cluster_n,
                args.kv_cluster_niter,
                args.seed,
                layer_idx,
                slice_start=sl0,
                slice_len_fixed=sl_len,
                seq_len_cap=seq_len,
            )
            k_fitted = int(labels_t.max().item()) + 1

            k0 = _layer_key(past, li)
            k0, _ = _bhsd_swap_if_needed(k0)
            feat_dim = int(k0.shape[1] * k0.shape[3])

            pc_by_id = {int(pc["cluster_id"]): pc for pc in ab["per_cluster"]}

            cluster_ks: List[torch.Tensor] = []
            label_ints: List[int] = []
            correct_after: List[bool] = []
            token_timesteps_list: List[List[int]] = []

            for cid in range(k_fitted):
                idxs = global_indices_for_cluster(labels_t, slice_start, slice_len, cid)
                # token_timesteps_list.append([int(i) + 1 for i in idxs])
                pc = pc_by_id.get(cid)
                if pc is None:
                    cluster_ks.append(torch.zeros(1, feat_dim, dtype=torch.float32))
                    label_ints.append(1)
                    correct_after.append(bool(ok_base))
                    continue
                ck = extract_cluster_k(past, idxs, layer_idx=li)
                cluster_ks.append(ck)
                if pc.get("skipped"):
                    ok_rm = ok_base
                else:
                    _, ok_rm, _ = method._score_item(item, pc["text"], question_idx=0)
                correct_after.append(bool(ok_rm))
                label_ints.append(assign_label(bool(ok_base), bool(ok_rm)))

            if k_fitted > k_target:
                cluster_ks = cluster_ks[:k_target]
                label_ints = label_ints[:k_target]
                correct_after = correct_after[:k_target]
                # token_timesteps_list = token_timesteps_list[:k_target]

            is_all_neutral = bool(ok_base) and all(l == 1 for l in label_ints)

            cluster_ks, label_ints = _pad_to_k(cluster_ks, label_ints, k_target, feat_dim)
            while len(correct_after) < k_target:
                correct_after.append(bool(ok_base))
            correct_after = correct_after[:k_target]

            if is_all_neutral:
                if random.random() > args.neutral_keep_prob:
                    print(f"[skip] question_id={global_qid} 全中性（50% 丢弃）")
                    global_qid += 1
                    continue

            cluster_mask = torch.tensor(
                [True] * min(k_fitted, k_target) + [False] * max(0, k_target - k_fitted),
                dtype=torch.bool,
            )

            record = {
                "question_id": global_qid,
                "cluster_ks": cluster_ks,
                "labels": torch.tensor(label_ints, dtype=torch.long),
                "cluster_mask": cluster_mask,
                "baseline_correct": bool(ok_base),
            }
            meta_line = {
                "question_id": global_qid,
                "task": args.task,
                "ablation_scope": args.ablation_scope,
                "input_dim": int(feat_dim),
                "k": k_target,
                "k_fitted": k_fitted,
                "clustering_layer": int(li),
                "slice_start": int(slice_start),
                "slice_len": int(slice_len),
                "baseline_correct": bool(ok_base),
                "labels": label_ints,
                "correct_after_removal": correct_after,
                "clusters_truncated": bool(k_fitted > k_target),
            }
            cnt = {"critical": 0, "neutral": 0, "dangerous": 0}
            cm_list = cluster_mask.tolist()
            for lb, m in zip(label_ints, cm_list):
                if not m:
                    continue
                if lb == 0:
                    cnt["critical"] += 1
                elif lb == 2:
                    cnt["dangerous"] += 1
                else:
                    cnt["neutral"] += 1
            meta_line["label_counts"] = cnt

            buf.append(record)
            with meta_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(meta_line, ensure_ascii=False) + "\n")

            if len(buf) >= args.shard_size:
                flush_shard()
            global_qid += 1
            print(f"[ok] question_id={record['question_id']} labels={label_ints[: min(8, len(label_ints))]}...")

        except Exception as e:
            print(f"[error] question_id={global_qid} {e}", file=sys.stderr)
            global_qid += 1
            continue

    flush_shard()
    print(f"[done] meta -> {meta_path}")


if __name__ == "__main__":
    main()
