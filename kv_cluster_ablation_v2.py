"""
V2：在传给 Judger 的完整 past KV 上，仅对 **Refiner 段** [e1, e2) 内的 token 位置做随机丢弃（默认 5%），
重复多轮试验；可选对 Judger 输出打分以统计正确率。打印风格对齐 kv_cluster_ablation.py 的 [kv_cluster_ablation] 行。

与 V1（按语义簇整簇删除）不同：不做 K-Means，只做 refiner 段内均匀随机位置删除。
"""
from __future__ import annotations

import random
import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from kv_cluster_ablation import deep_clone_past, prune_past_key_values
from kv_cluster_viz import get_true_kv_seq_len, warn_if_kv_seq_lens_mismatch


def _judger_gen_elapsed_seconds() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def _refiner_segment_range(
    segment_ends: Tuple[int, int, int],
    seq_len: int,
) -> Tuple[int, int]:
    """Refiner 在完整 KV 序列中的全局下标区间 [e1, e2)（planner/critic/refiner 三段划分）。"""
    e0, e1, e2 = segment_ends
    if e2 != seq_len:
        raise ValueError(
            f"kv 段边界与当前 cache 不一致: e2={e2} seq_len={seq_len}"
        )
    return e1, e2


def build_keep_indices_random_ref_drop(
    e1: int,
    e2: int,
    seq_len: int,
    drop_fraction: float,
    rng: random.Random,
) -> Tuple[torch.Tensor, int]:
    """
    在全局位置 [0, seq_len) 中，仅从 [e1, e2)（Refiner 段）随机去掉约 drop_fraction 比例的位置，其余全部保留。
    返回 (keep_indices 升序 CPU long, n_drop)。
    """
    if not (0.0 <= drop_fraction < 1.0):
        raise ValueError(f"drop_fraction 须在 [0,1) 内，得到 {drop_fraction}")
    ref_positions = list(range(e1, e2))
    ref_len = len(ref_positions)
    if ref_len == 0:
        keep = list(range(seq_len))
        return torch.tensor(keep, dtype=torch.long), 0
    n_drop = int(round(ref_len * drop_fraction))
    if drop_fraction > 0 and n_drop < 1:
        n_drop = 1
    n_drop = min(n_drop, ref_len - 1)
    if n_drop <= 0:
        keep = list(range(seq_len))
        return torch.tensor(keep, dtype=torch.long), 0
    drop_set = set(rng.sample(ref_positions, n_drop))
    keep = [p for p in range(seq_len) if p not in drop_set]
    return torch.tensor(keep, dtype=torch.long), n_drop


def run_kv_cluster_ablation_v2_judger(
    model,
    judger_ids: torch.Tensor,
    judger_mask: torch.Tensor,
    past_kv,
    *,
    latent_steps: int = 80,
    args,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    segment_ends: Tuple[int, int, int],
    drop_fraction: float = 0.05,
    num_trials: int = 20,
    ablation_seed: Optional[int] = None,
    score_fn: Optional[Callable[[str], bool]] = None,
) -> Dict[str, Any]:
    """
    batch_size 必须为 1。对 Refiner 段 [e1,e2) 内 token 随机丢弃 drop_fraction（每轮独立抽样），再跑 Judger。

    latent_steps: 与 V1 接口对齐；V2 随机丢弃作用在 **整段 Refiner [e1,e2)**，不使用该参数。

    score_fn: 若提供，对 baseline 与各 trial 的 Judger 输出文本调用 score_fn(text) -> bool，用于打印与返回统计。
    ablation_seed: 控制随机丢位置；None 则用 getattr(args, 'seed', 42)。
    """
    _ = latent_steps  # API 对齐 V1；V2 仅在完整 refiner 段上随机丢 token
    if judger_ids.shape[0] != 1:
        raise ValueError("kv_cluster_ablation_v2 仅支持 batch_size==1")
    if past_kv is None:
        raise ValueError("需要非空的 past_key_values")

    warn_if_kv_seq_lens_mismatch(past_kv)
    seq_len = get_true_kv_seq_len(past_kv)
    e1, e2 = _refiner_segment_range(segment_ends, seq_len)
    ref_len = e2 - e1

    base_seed = int(ablation_seed if ablation_seed is not None else getattr(args, "seed", 42))

    device = judger_ids.device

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

    baseline_ok: Optional[bool] = None
    if score_fn is not None:
        try:
            baseline_ok = bool(score_fn(baseline_text))
        except Exception as ex:
            warnings.warn(f"score_fn(baseline) 失败: {ex}", UserWarning, stacklevel=2)
            baseline_ok = False

    trials: List[Dict[str, Any]] = []

    for ti in range(num_trials):
        trial_rng = random.Random(base_seed + 10007 * (ti + 1))
        keep_idx = build_keep_indices_random_ref_drop(e1, e2, seq_len, drop_fraction, trial_rng)[0]
        keep_idx = keep_idx.to(device=device)
        past_pruned = prune_past_key_values(deep_clone_past(past_kv), 0, keep_idx)
        _t1 = time.perf_counter()
        gen_c, _ = model.generate_text_batch(
            judger_ids,
            judger_mask,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            past_key_values=past_pruned,
        )
        jsec = _judger_gen_elapsed_seconds() - _t1
        txt = gen_c[0].strip()
        ok: Optional[bool] = None
        if score_fn is not None:
            try:
                ok = bool(score_fn(txt))
            except Exception as ex:
                warnings.warn(f"score_fn(trial{ti}) 失败: {ex}", UserWarning, stacklevel=2)
                ok = False
        trials.append(
            {
                "trial": ti,
                "text": txt,
                "correct": ok,
                "judger_gen_seconds": float(jsec),
            }
        )

    n_ok = sum(1 for tr in trials if tr.get("correct") is True)
    n_scored = sum(1 for tr in trials if tr.get("correct") is not None)
    mean_acc = (n_ok / n_scored) if n_scored > 0 else None

    e0, _, _ = segment_ends
    out: Dict[str, Any] = {
        "ablation_mode": "random_ref_drop_v2",
        "segment_ends": {"planner_end": e0, "critic_end": e1, "total_len": e2},
        "refiner_span": (e1, e2),
        "refiner_len": ref_len,
        "drop_fraction": float(drop_fraction),
        "num_trials": int(num_trials),
        "ablation_seed": base_seed,
        "baseline_text": baseline_text,
        "baseline_correct": baseline_ok,
        "baseline_judger_seconds": float(baseline_judger_seconds),
        "trials": trials,
        "mean_trial_accuracy": mean_acc,
        "num_trials_correct": int(n_ok),
        "num_trials_scored": int(n_scored),
    }

    # 与 kv_cluster_ablation 类似的单行摘要
    parts: List[str] = [f"baseline={baseline_judger_seconds:.3f}s"]
    if baseline_ok is not None:
        parts.append(f"base_ok={int(baseline_ok)}")
    for tr in trials[: min(8, len(trials))]:
        j = tr["judger_gen_seconds"]
        oc = tr.get("correct")
        oc_s = "—" if oc is None else str(int(oc))
        parts.append(f"t{tr['trial']}={j:.3f}s,ok={oc_s}")
    if len(trials) > 8:
        parts.append("...")
    if mean_acc is not None:
        parts.append(f"mean_acc={mean_acc:.3f}({n_ok}/{n_scored})")

    print(
        f"[kv_cluster_ablation_v2] refiner_len={ref_len} drop={drop_fraction:.1%} trials={num_trials} | "
        + " | ".join(parts)
    )
    return out


def main() -> None:
    """
    命令行入口：加载 HF 模型 + LatentMAS，对数据集中若干条样本跑 Refiner 段随机丢 KV 的 V2 消融。

    示例（在 LatentMAS 目录下）::

        python kv_cluster_ablation_v2.py --model_name Qwen/Qwen3-4B --task gsm8k --split test \\
            --max_samples 3 --device cuda --latent_steps 80

        python kv_cluster_ablation_v2.py --max_samples 5 --drop_fraction 0.05 --num_trials 10 --seed 42
    """
    import argparse
    import sys
    from pathlib import Path

    _root = Path(__file__).resolve().parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    from models import ModelWrapper
    from methods.latent_mas import LatentMASMethod
    from train.collect_kv_cluster_data import _build_args_ns, _load_dataset
    from utils import auto_device, set_seed

    p = argparse.ArgumentParser(description="KV 随机丢 Refiner KV（V2）快速试验")
    p.add_argument("--model_name", type=str, default="Qwen/Qwen3-4B")
    p.add_argument("--task", type=str, default="gsm8k")
    p.add_argument("--split", type=str, default="test")
    p.add_argument("--start_id", type=int, default=0, help="数据集起始下标（含）")
    p.add_argument(
        "--end_id",
        type=int,
        default=None,
        help="数据集结束下标（不含）；默认到末尾",
    )
    p.add_argument(
        "--max_samples",
        type=int,
        default=3,
        help="在 [start_id,end_id) 截断后再最多跑几条（<=0 表示不额外截断）",
    )
    p.add_argument(
        "--triviaqa_subset",
        type=str,
        default="rc.nocontext",
        help="仅 task=triviaqa 时有效",
    )
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--latent_steps", type=int, default=80)
    p.add_argument("--judger_max_new_tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument(
        "--prompt",
        type=str,
        choices=["sequential", "hierarchical"],
        default="sequential",
    )
    p.add_argument("--kv_cluster_n", type=int, default=20)
    p.add_argument("--kv_cluster_niter", type=int, default=20)
    p.add_argument("--kv_cluster_layer", type=int, default=-1)
    p.add_argument(
        "--ablation_scope",
        type=str,
        choices=["refiner", "critic"],
        default="refiner",
        help="仅用于补齐 args；V2 消融固定针对 Refiner 段 KV",
    )
    p.add_argument("--drop_fraction", type=float, default=0.05)
    p.add_argument("--num_trials", type=int, default=20)
    p.add_argument(
        "--ablation_seed",
        type=int,
        default=None,
        help="随机丢 token 的种子；默认用 --seed",
    )
    p.add_argument(
        "--no_score",
        action="store_true",
        help="不算正确率（不传 score_fn），只跑生成与耗时",
    )
    p.add_argument(
        "--attn_implementation",
        type=str,
        default="auto",
    )
    args = p.parse_args()

    set_seed(args.seed)
    random.seed(args.seed)

    raw = _build_args_ns(args)
    raw.latent_steps = args.latent_steps
    raw.prompt = args.prompt
    raw.kv_cluster_n = args.kv_cluster_n
    raw.kv_cluster_niter = args.kv_cluster_niter
    raw.kv_cluster_layer = args.kv_cluster_layer
    raw.kv_cluster_ablation_scope = args.ablation_scope
    raw.kv_cluster_ablation = True
    raw.generate_bs = 1

    full_ds = _load_dataset(
        args.task,
        args.split,
        triviaqa_subset=args.triviaqa_subset,
    )
    n_full = len(full_ds)
    end = n_full if args.end_id is None else args.end_id
    if args.start_id < 0 or args.start_id > n_full:
        raise SystemExit(f"[error] start_id 越界: {args.start_id} / len={n_full}")
    if end < args.start_id:
        raise SystemExit("[error] end_id < start_id")
    end = min(end, n_full)
    subset = full_ds[args.start_id:end]
    if args.max_samples > 0:
        subset = subset[: args.max_samples]
    if not subset:
        raise SystemExit("[error] 没有可运行的样本（检查 start_id / end_id / max_samples）")

    print(
        f"[kv_cluster_ablation_v2:main] 数据集 task={args.task} split={args.split} "
        f"区间 [{args.start_id}, {end}) -> 本 run 共 {len(subset)} 条"
    )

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

    results: List[Dict[str, Any]] = []
    for i, item in enumerate(subset):
        print(f"\n========== 样本 {i + 1}/{len(subset)} (全局约 index {args.start_id + i}) ==========")
        try:
            st = method.accumulate_kv_until_judger([item])
            past = st["past_kv"]
            seg = st["segment_ends"]
            ji = st["judger_ids"]
            jm = st["judger_mask"]

            def _score_fn(text: str) -> bool:
                _, ok, _ = method._score_item(item, text, question_idx=0)
                return bool(ok)

            score_fn = None if args.no_score else _score_fn

            out = run_kv_cluster_ablation_v2_judger(
                model,
                ji,
                jm,
                past,
                latent_steps=args.latent_steps,
                args=raw,
                max_new_tokens=args.judger_max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                segment_ends=seg,
                drop_fraction=args.drop_fraction,
                num_trials=args.num_trials,
                ablation_seed=args.ablation_seed,
                score_fn=score_fn,
            )
            results.append(out)
        except Exception as e:
            print(f"[error] 样本 {i}: {e}", file=sys.stderr)
            import traceback

            traceback.print_exc()

    if results:
        accs = [r["mean_trial_accuracy"] for r in results if r.get("mean_trial_accuracy") is not None]
        if accs:
            print(
                f"\n[kv_cluster_ablation_v2:main] 完成 {len(results)} 条；"
                f"各题 mean_trial_accuracy 均值 = {sum(accs)/len(accs):.4f}"
            )
        elif args.no_score:
            print(
                f"\n[kv_cluster_ablation_v2:main] 完成 {len(results)} 条（未统计正确率：已指定 --no_score）"
            )
        else:
            print(f"\n[kv_cluster_ablation_v2:main] 完成 {len(results)} 条（mean_trial_accuracy 无有效值）")


if __name__ == "__main__":
    main()
