"""
离线计算 KV 语义簇的额外指标（与 latent_mas 中 Judger 前 past_kv 同构）。

须保存真实 rollout 轨迹（由 generate_latent_batch(need_rollout_metrics=True) 与各 agent 拼接得到），
勿再用整段 pad 的 prefix_token_ids 伪造 forward。

用法示例：

  python run_kv_cluster_extra_metrics.py \\
    --model_name Qwen/Qwen3-4B \\
    --artifacts kv_metrics_artifacts.pt

artifacts 文件可为 torch.save 的字典，键包括：
  - past_key_values: 与 Judger 前一致的 KV
  - segment_ends: (planner_end, critic_end, total_len)
  - latent_steps: int
  - ablation_scope: "refiner" 或 "critic"
  - rollout_hidden_last: Tensor [L, D] 或 [1, L, D]，与 get_true_kv_seq_len(past) 对齐
  - entropy_per_pos_global: Tensor [L]，与上同长度（真实 logits 熵）
  - n_clusters: int（可选，默认 8）
  - n_iter, seed, layer_idx（可选）
  - last_hidden: 可选 [hidden_dim]，用于 AnswerSim（--answer_ref last_hidden_k）

若缺少 rollout_hidden_last / entropy_per_pos_global，则 trajectory_metrics 为 False，
仅计算 K 一致性与 AnswerSim（与线上一致）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

import torch
from transformers import AutoModelForCausalLM

try:
    from transformers.cache_utils import Cache
except ImportError:
    Cache = None

from kv_cluster_extra_metrics import compute_kv_cluster_metrics, metrics_to_serializable


def move_past_kv_to_device(past_kv: Any, device: torch.device) -> Any:
    """将 past_key_values（tuple 或 transformers Cache）中的张量移到 device，供与 model 同设备计算。"""
    if past_kv is None:
        return None
    if isinstance(past_kv, torch.Tensor):
        return past_kv.to(device)
    if Cache is not None and isinstance(past_kv, Cache):
        if hasattr(past_kv, "to") and callable(getattr(past_kv, "to")):
            try:
                return past_kv.to(device)
            except (TypeError, AttributeError, RuntimeError):
                pass
        if hasattr(past_kv, "to_legacy_cache") and hasattr(past_kv.__class__, "from_legacy_cache"):
            legacy = past_kv.to_legacy_cache()
            moved = tuple(tuple(t.to(device) for t in layer) for layer in legacy)
            return past_kv.__class__.from_legacy_cache(moved)
        raise TypeError(
            "past_key_values 为 transformers Cache，但无法迁移到 device："
            "缺少可用的 .to() 或 to_legacy_cache/from_legacy_cache 回退路径。"
        )
    if isinstance(past_kv, (tuple, list)):
        ctor = type(past_kv)
        return ctor(move_past_kv_to_device(x, device) for x in past_kv)
    if hasattr(past_kv, "to"):
        return past_kv.to(device)
    return past_kv


def load_artifacts(path: str) -> Dict[str, Any]:
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(path, map_location="cpu")
    if not isinstance(obj, dict):
        raise ValueError("artifacts 必须是 dict")
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description="KV 语义簇：熵 / 一致性 / AnswerSim / hidden delta")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--artifacts", type=str, required=True, help="torch.save 的 .pt / .pkl 字典路径")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--answer_ref",
        type=str,
        choices=["last_slice_token_k", "last_hidden_k"],
        default="last_hidden_k",
        help="AnswerSim：切片末 token 的 K，或 last_hidden 经 k_proj（需 artifacts 含 last_hidden）",
    )
    parser.add_argument("--out_json", type=str, default="", help="可选，将结果写入该 JSON 路径")
    args = parser.parse_args()

    art = load_artifacts(args.artifacts)
    required = ["past_key_values", "segment_ends", "latent_steps", "ablation_scope"]
    for k in required:
        if k not in art:
            raise KeyError(f"artifacts 缺少键: {k}")

    seg = art["segment_ends"]
    if isinstance(seg, (list, tuple)) and len(seg) == 3:
        segment_ends = (int(seg[0]), int(seg[1]), int(seg[2]))
    else:
        raise ValueError("segment_ends 须为长度 3 的 tuple/list")

    H = art.get("rollout_hidden_last")
    E = art.get("entropy_per_pos_global")
    if H is not None and not isinstance(H, torch.Tensor):
        H = torch.tensor(H, dtype=torch.float32)
    if E is not None and not isinstance(E, torch.Tensor):
        E = torch.tensor(E, dtype=torch.float32)
    if H is not None and isinstance(H, torch.Tensor) and H.dim() == 3 and int(H.shape[0]) == 1:
        H = H.squeeze(0)
    if H is not None and E is not None:
        if int(H.shape[0]) != int(E.numel()):
            raise ValueError(
                f"rollout_hidden_last 长度 {H.shape[0]} 与 "
                f"entropy_per_pos_global 长度 {E.numel()} 不一致"
            )

    last_h = art.get("last_hidden")
    if last_h is not None and not isinstance(last_h, torch.Tensor):
        last_h = torch.tensor(last_h, dtype=torch.float32)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=(torch.bfloat16 if torch.cuda.is_available() else torch.float32),
    ).to(device)
    model.eval()

    past_kv = move_past_kv_to_device(art["past_key_values"], device)

    metrics = compute_kv_cluster_metrics(
        past_kv=past_kv,
        model=model,
        segment_ends=segment_ends,
        latent_steps=int(art["latent_steps"]),
        ablation_scope=str(art["ablation_scope"]),
        n_clusters=int(art.get("n_clusters", 8)),
        n_iter=int(art.get("n_iter", 20)),
        seed=int(art.get("seed", 42)),
        layer_idx=int(art.get("layer_idx", -1)),
        last_hidden=last_h,
        rollout_hidden_last=H,
        entropy_per_pos_global=E,
        answer_ref=args.answer_ref,
    )
    ser = metrics_to_serializable(metrics)
    print(json.dumps(ser, ensure_ascii=False, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(ser, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[saved] {args.out_json}", file=sys.stderr)


if __name__ == "__main__":
    main()
