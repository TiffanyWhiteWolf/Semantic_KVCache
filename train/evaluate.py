"""
加载训练产生的 checkpoint，在指定划分（默认 test）上评估 macro-F1 与 per-class 指标。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Set

import torch
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from train.dataset import (
    KVClusterRecordDataset,
    collate_kv_batch,
    filter_by_question_ids,
    load_shard_records,
)
from train.model import KVClusterClassifier
from train.train import (
    _make_loss_fn,
    _parse_class_alpha,
    evaluate as run_evaluate,
)
from train.utils import load_split, resolve_split_uid_strategy


def parse_args() -> argparse.Namespace:
    _default_data = _ROOT / "data"
    p = argparse.ArgumentParser(description="KV 簇分类器评估")
    p.add_argument("--checkpoint", type=str, required=True, help="checkpoint_best.pt 路径")
    p.add_argument("--data_dir", type=str, default=str(_default_data))
    p.add_argument(
        "--shard_file_tag",
        type=str,
        default="",
        help="只加载 shard_{tag}_*.pt（与 collect 的 --file_tag 一致）；默认空表示全部 shard_*.pt",
    )
    p.add_argument("--split_file", type=str, default="kv_splits.json")
    p.add_argument("--split", type=str, choices=("train", "val", "test"), default="test")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out_json", type=str, default="", help="可选，写出详细指标 JSON")
    p.add_argument(
        "--split_uid_strategy",
        type=str,
        choices=("auto", "question_id", "composite", ""),
        default="",
        help="覆盖 checkpoint 中的划分策略；默认空表示用 ckpt/kv_splits.json 中的记录",
    )
    p.add_argument(
        "--split_default_namespace",
        type=str,
        default="",
        help="与训练时 --split_default_namespace 一致（composite 时）",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_file():
        print(f"找不到 checkpoint: {ckpt_path}", file=sys.stderr)
        sys.exit(1)

    ckpt: Dict[str, Any] = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    saved_args = ckpt.get("args", {})
    n_clusters = int(saved_args.get("n_clusters", 20))
    input_dim = int(saved_args.get("input_dim", 1024))
    embed_dim = int(saved_args.get("embed_dim", 256))
    num_queries = int(saved_args.get("num_queries", 4))
    n_heads = int(saved_args.get("n_heads", 4))
    n_layers = int(saved_args.get("n_layers", 2))
    ffn_dim = int(saved_args.get("ffn_dim", 512))

    data_dir = Path(args.data_dir)
    tag = (args.shard_file_tag or "").strip() or None
    records = load_shard_records(str(data_dir), shard_file_tag=tag)
    sp = load_split(data_dir / args.split_file)
    if sp is None:
        print(f"缺少划分文件 {data_dir / args.split_file}，请先运行训练生成 kv_splits.json", file=sys.stderr)
        sys.exit(1)
    key = f"{args.split}_ids"
    id_set: Set[int] = set(sp[key])

    strat = (args.split_uid_strategy or "").strip()
    if not strat:
        strat = saved_args.get("split_uid_strategy_resolved")
    if strat is None or strat == "":
        strat = sp.get("split_uid_strategy") or saved_args.get("split_uid_strategy")
    if strat is None or strat == "":
        strat = "question_id"
    dns = args.split_default_namespace
    if not dns:
        dns = saved_args.get("split_default_namespace")
    if dns is None or dns == "":
        dns = sp.get("split_default_namespace") or ""
    dns = str(dns or "")
    if strat == "auto":
        strat = resolve_split_uid_strategy(records, "auto", dns)

    subset = filter_by_question_ids(records, id_set, strat, dns)
    if not subset:
        print(f"划分 {args.split} 无样本", file=sys.stderr)
        sys.exit(1)

    ds = KVClusterRecordDataset(subset, n_clusters=n_clusters)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_kv_batch,
        num_workers=0,
    )

    device = torch.device(args.device)
    model = KVClusterClassifier(
        input_dim=input_dim,
        embed_dim=embed_dim,
        num_queries=num_queries,
        n_heads=n_heads,
        n_layers=n_layers,
        ffn_dim=ffn_dim,
        n_clusters=n_clusters,
        n_classes=3,
    ).to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    loss_type = ckpt.get("loss_type") or saved_args.get("loss_type") or "focal"
    gamma = float(ckpt.get("focal_gamma", saved_args.get("focal_gamma", 2.0)))
    if ckpt.get("class_alpha") is not None:
        alpha = torch.tensor(ckpt["class_alpha"], dtype=torch.float32, device=device)
    elif ckpt.get("class_weight") is not None:
        alpha = torch.tensor(ckpt["class_weight"], dtype=torch.float32, device=device)
    else:
        alpha = _parse_class_alpha(
            str(saved_args.get("class_alpha", "1,1,1")), device
        )
    loss_fn = _make_loss_fn(loss_type, alpha, gamma)

    metrics = run_evaluate(model, loader, loss_fn, device)

    out = {
        "split": args.split,
        "n_samples": len(subset),
        "loss": metrics["loss"],
        "macro_f1": metrics["macro_f1"],
        "per_class": metrics["per_class"],
        "question_all_correct_acc": metrics["question_all_correct_acc"],
        "bad_cluster_precision": metrics["bad_cluster_precision"],
        "bad_cluster_recall": metrics["bad_cluster_recall"],
        "bad_cluster_f1": metrics["bad_cluster_f1"],
        "n_questions_eval": metrics["n_questions_eval"],
        "confusion_matrix": metrics["confusion"].tolist(),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
