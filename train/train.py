"""
KV 簇分类器训练入口：AdamW +（OneCycleLR 或线性递减 LR）、Focal/CE 损失、早停、wandb。
训练集可对中性类簇位下采样（--neutral_keep_frac）；验证/测试为全量 mask。
多卡：torchrun --nproc_per_node=N -m train.train ...
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Set

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

# 包内导入：支持 `python train/train.py` 与 `python -m train.train`
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from train.dataset import (
    KVClusterRecordDataset,
    apply_neutral_undersample_train,
    collate_kv_batch,
    count_masked_cluster_labels,
    load_shard_records,
    filter_by_question_ids,
)
from train.model import KVClusterClassifier
from train.utils import (
    bad_cluster_binary_metrics,
    confusion_stats,
    load_split,
    resolve_split_uid_strategy,
    save_split,
    seed_everything,
    split_question_ids,
    split_uids_from_records,
)


def parse_args() -> argparse.Namespace:
    _default_data = _ROOT / "data" /"summary"
    p = argparse.ArgumentParser(description="KV 语义簇三分类器训练")
    p.add_argument("--data_dir", type=str, default=str(_default_data), help="含 shard_*.pt 的目录")
    p.add_argument(
        "--shard_file_tag",
        type=str,
        default="",
        help="只加载 shard_{tag}_*.pt（与 collect 的 --file_tag 一致）；默认空表示加载全部 shard_*.pt",
    )
    p.add_argument("--split_file", type=str, default="kv_splits.json", help="相对 data_dir 的划分文件")
    p.add_argument("--output_dir", type=str, default=str(_ROOT / "checkpoints"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="每卡 batch 大小（torchrun 多进程 DDP 时有效全局 batch ≈ batch_size × GPU 数）",
    )
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument(
        "--no_ddp_linear_lr_scale",
        action="store_true",
        help="默认在 DDP 下将优化器初始学习率按 Linear Scaling Rule 乘以 GPU 数；加此选项则保持 --lr 不变",
    )
    p.add_argument(
        "--lr_scheduler",
        type=str,
        choices=("onecycle", "linear"),
        default="onecycle",
        help="onecycle=OneCycleLR；linear=从当前 lr 线性降到 --lr_linear_min（按 optimizer step）",
    )
    p.add_argument(
        "--lr_linear_min",
        type=float,
        default=0.0,
        help="与 --lr_scheduler linear 联用：训练结束时的学习率下界（起点为 effective_lr）",
    )
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--n_clusters", type=int, default=20)
    p.add_argument("--input_dim", type=int, default=1024)
    p.add_argument("--embed_dim", type=int, default=128)
    p.add_argument("--num_queries", type=int, default=4)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--ffn_dim", type=int, default=512)
    p.add_argument("--early_stop_patience", type=int, default=15)
    p.add_argument(
        "--early_stop_metric",
        type=str,
        choices=("macro_f1", "bad_cluster_f1", "val_loss"),
        default="macro_f1",
        help="早停与保存最佳 checkpoint：macro_f1/bad_cluster_f1 越大越好；val_loss 越小越好",
    )
    p.add_argument(
        "--neutral_keep_frac",
        type=float,
        default=0.25,
        help="训练集上对中性类(1)簇位随机保留比例；约 0.25≈下采样到 1/4；1.0 关闭",
    )
    p.add_argument(
        "--loss_type",
        type=str,
        choices=("focal", "ce"),
        default="focal",
        help="focal=Focal Loss；ce=加权交叉熵",
    )
    p.add_argument("--focal_gamma", type=float, default=2.0, help="Focal Loss γ，易分类样本权重 ∝ (1-p_t)^γ")
    p.add_argument(
        "--class_alpha",
        type=str,
        default="1,1,1",
        help="三类 CE/Focal 中 α（逗号分隔三个数，对应 class 0,1,2）",
    )
    p.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="DataLoader worker 数；Windows 上若多进程报错可保持 0，Linux 上可设 4",
    )
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--wandb", action="store_true", help="启用 Weights & Biases")
    p.add_argument("--wandb_project", type=str, default="semantic-kv-cluster")
    p.add_argument("--wandb_run_name", type=str, default="")
    p.add_argument("--train_ratio", type=float, default=0.8)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument(
        "--split_uid_strategy",
        type=str,
        choices=("auto", "question_id", "composite"),
        default="auto",
        help="划分用的样本 ID：多任务合并且 question_id 重复时用 composite（需 task 字段或 --split_default_namespace）；auto 自动检测",
    )
    p.add_argument(
        "--split_default_namespace",
        type=str,
        default="",
        help="composite 时若某条 record 无 task/dataset，可在此填全局命名空间（如单任务 shard）；也可与 per-record task 混用",
    )
    return p.parse_args()


def _ensure_split(
    records: list,
    data_dir: Path,
    split_name: str,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    *,
    write_file: bool = True,
    split_uid_strategy: str = "question_id",
    split_default_namespace: str = "",
) -> Dict[str, Set[int]]:
    split_path = data_dir / split_name
    loaded = load_split(split_path)
    if loaded is not None:
        return {
            "train": set(loaded["train_ids"]),
            "val": set(loaded["val_ids"]),
            "test": set(loaded["test_ids"]),
        }
    uids = split_uids_from_records(
        records,
        split_uid_strategy,
        default_namespace=split_default_namespace,
    )
    tr, va, te = split_question_ids(uids, seed, train_ratio, val_ratio)
    if write_file:
        save_split(
            split_path,
            tr,
            va,
            te,
            seed,
            train_ratio,
            val_ratio,
            split_uid_strategy=split_uid_strategy,
            split_default_namespace=split_default_namespace,
        )
    return {"train": tr, "val": va, "test": te}


def _batch_model_inputs(batch: Dict[str, Any], device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        "cluster_ks_padded": batch["cluster_ks_padded"].to(device),
        "cluster_token_pad_mask": batch["cluster_token_pad_mask"].to(device),
    }


def _metric_value(metrics: Dict[str, Any], name: str) -> float:
    return float(metrics[name])


def _build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    name: str,
    eff_lr: float,
    total_steps: int,
    lr_linear_min: float,
) -> Any:
    if name == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=eff_lr,
            total_steps=total_steps,
            pct_start=0.05,
        )
    if name == "linear":
        end_factor = (lr_linear_min / eff_lr) if eff_lr > 1e-12 else 0.0
        end_factor = max(0.0, min(1.0, end_factor))
        return torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=end_factor,
            total_iters=total_steps,
        )
    raise ValueError(f"未知 lr_scheduler: {name}")


def _ce_flat(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: Optional[torch.Tensor],
    alpha: Optional[torch.Tensor],
) -> torch.Tensor:
    """logits [B,K,C]，可选 mask [B,K] 仅对 True 位置计损失；alpha 为 per-class 权重。"""
    c = logits.size(-1)
    lf = logits.reshape(-1, c)
    lt = labels.reshape(-1)
    per = F.cross_entropy(lf, lt, weight=alpha, reduction="none")
    if mask is None:
        return per.mean()
    m = mask.reshape(-1).float().to(per.device)
    return (per * m).sum() / m.sum().clamp(min=1e-8)


def _focal_flat(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: Optional[torch.Tensor],
    alpha: Optional[torch.Tensor],
    gamma: float,
) -> torch.Tensor:
    """
    Focal Loss（与 mask 对齐的簇位）；alpha 传入 F.cross_entropy 的 class weight。
    pt = exp(-ce) 为真实类上的模型概率。
    """
    c = logits.size(-1)
    lf = logits.reshape(-1, c)
    lt = labels.reshape(-1)
    ce = F.cross_entropy(lf, lt, weight=alpha, reduction="none")
    pt = torch.exp(-ce).clamp(min=1e-7, max=1.0 - 1e-7)
    focal = ((1.0 - pt) ** gamma) * ce
    if mask is None:
        return focal.mean()
    m = mask.reshape(-1).float().to(focal.device)
    return (focal * m).sum() / m.sum().clamp(min=1e-8)


def _parse_class_alpha(s: str, device: torch.device) -> torch.Tensor:
    parts = [float(x.strip()) for x in s.split(",")]
    if len(parts) != 3:
        raise ValueError(f"class_alpha 需要 3 个数，得到 {len(parts)}: {s!r}")
    return torch.tensor(parts, dtype=torch.float32, device=device)


def _make_loss_fn(
    loss_type: str,
    alpha: torch.Tensor,
    gamma: float,
):
    if loss_type == "ce":
        return lambda logits, labels, mask: _ce_flat(logits, labels, mask, alpha)
    if loss_type == "focal":
        return lambda logits, labels, mask: _focal_flat(
            logits, labels, mask, alpha, gamma
        )
    raise ValueError(f"未知 loss_type: {loss_type}")


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[Any],
    loss_fn: Any,
    device: torch.device,
    max_grad_norm: float = 1.0,
) -> float:
    model.train()
    total = 0.0
    n_batches = 0
    for batch in loader:
        labels = batch["labels"].to(device)
        mask = batch.get("cluster_mask")
        if mask is not None:
            mask = mask.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(_batch_model_inputs(batch, device))
        loss = loss_fn(logits, labels, mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total += float(loss.item())
        n_batches += 1
    return total / max(n_batches, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """整段在 no_grad 下；question_all_correct_acc 与簇级 logits 使用同一 pred = argmax(logits)。"""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_logits = []
    all_labels = []
    n_questions = 0
    n_question_all_correct = 0
    for batch in loader:
        labels = batch["labels"].to(device)
        mask = batch.get("cluster_mask")
        if mask is not None:
            mask = mask.to(device)
        logits = model(_batch_model_inputs(batch, device))
        loss = loss_fn(logits, labels, mask)
        total_loss += float(loss.item())
        n_batches += 1
        c = logits.size(-1)
        pred = logits.argmax(dim=-1)
        bsz = pred.size(0)
        for bi in range(bsz):
            m = mask[bi] if mask is not None else torch.ones(pred.size(1), dtype=torch.bool, device=device)
            if not bool(m.any()):
                continue
            n_questions += 1
            if bool((pred[bi, m] == labels[bi, m]).all()):
                n_question_all_correct += 1
        if mask is not None:
            all_logits.append(logits[mask])
            all_labels.append(labels[mask])
        else:
            all_logits.append(logits.reshape(-1, c))
            all_labels.append(labels.reshape(-1))
    logits_cat = torch.cat(all_logits, dim=0)
    labels_cat = torch.cat(all_labels, dim=0)
    macro_f1, per_acc, cm = confusion_stats(logits_cat, labels_cat)
    pred_np = logits_cat.argmax(dim=-1).cpu().numpy()
    t_np = labels_cat.cpu().numpy()
    bad_bin = bad_cluster_binary_metrics(pred_np, t_np)
    q_acc = (
        float(n_question_all_correct / n_questions) if n_questions > 0 else 0.0
    )
    return {
        "loss": total_loss / max(n_batches, 1),
        "macro_f1": macro_f1,
        "per_class": per_acc,
        "confusion": cm,
        "question_all_correct_acc": q_acc,
        "n_questions_eval": n_questions,
        **bad_bin,
    }


def main() -> None:
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    use_ddp = world_size > 1
    is_main = local_rank == 0

    if use_ddp:
        if torch.cuda.is_available():
            dist.init_process_group(backend="nccl")
            torch.cuda.set_device(local_rank)
        else:
            dist.init_process_group(backend="gloo")
        device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    else:
        device = torch.device(args.device)

    seed_everything(args.seed + local_rank)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    tag = (args.shard_file_tag or "").strip() or None
    records = load_shard_records(str(data_dir), shard_file_tag=tag)
    if not records:
        hint = f"shard_{args.shard_file_tag}_*.pt" if tag else "shard_*.pt"
        if is_main:
            print(f"[错误] 在 {data_dir} 未找到 {hint} 或其中无记录。", file=sys.stderr)
        sys.exit(1)

    try:
        resolved = resolve_split_uid_strategy(
            records,
            args.split_uid_strategy,
            args.split_default_namespace,
        )
    except ValueError as e:
        if is_main:
            print(f"[错误] {e}", file=sys.stderr)
        sys.exit(1)
    setattr(args, "split_uid_strategy_resolved", resolved)
    if is_main and resolved != "question_id":
        print(
            f"[划分] --split_uid_strategy={args.split_uid_strategy} → 实际使用 {resolved!r} "
            f"（避免不同任务 question_id 撞车）"
        )

    split_path = data_dir / args.split_file
    if is_main:
        _ensure_split(
            records,
            data_dir,
            args.split_file,
            args.seed,
            args.train_ratio,
            args.val_ratio,
            write_file=True,
            split_uid_strategy=resolved,
            split_default_namespace=args.split_default_namespace,
        )
    if use_ddp:
        dist.barrier()
    loaded_sp = load_split(split_path)
    if loaded_sp is None:
        if is_main:
            print(f"[错误] 无法读取划分文件 {split_path}", file=sys.stderr)
        sys.exit(1)
    splits = {
        "train": set(loaded_sp["train_ids"]),
        "val": set(loaded_sp["val_ids"]),
        "test": set(loaded_sp["test_ids"]),
    }

    train_recs = filter_by_question_ids(
        records,
        splits["train"],
        resolved,
        args.split_default_namespace,
    )
    val_recs = filter_by_question_ids(
        records,
        splits["val"],
        resolved,
        args.split_default_namespace,
    )
    test_recs = filter_by_question_ids(
        records,
        splits["test"],
        resolved,
        args.split_default_namespace,
    )
    if is_main:
        print(
            f"[数据] 总 {len(records)} 条 | 训练 {len(train_recs)} | 验证 {len(val_recs)} | 测试 {len(test_recs)}"
        )
        if len(train_recs) == 0:
            print(
                "[警告] 训练集为空：若刚改过划分策略，请删除旧的 kv_splits.json 后重训。",
                file=sys.stderr,
            )

    n_train_before = len(train_recs)
    train_recs = apply_neutral_undersample_train(
        train_recs,
        n_clusters=args.n_clusters,
        keep_neutral_frac=args.neutral_keep_frac,
        seed=args.seed,
    )
    if is_main:
        if args.neutral_keep_frac < 1.0:
            print(
                f"[数据] 训练集中性类簇位下采样 keep={args.neutral_keep_frac}: "
                f"{n_train_before} 条 → {len(train_recs)} 条（整题无有效簇已丢弃）"
            )
        n0, n1, n2 = count_masked_cluster_labels(train_recs, args.n_clusters)
        nt = n0 + n1 + n2
        if nt > 0:
            print(
                f"[数据] 训练集簇位标签（mask 内，下采样后） "
                f"class0={n0}  class1(neutral)={n1}  class2={n2}  |  合计={nt}  "
                f"比例≈ {n0 / nt:.3f} : {n1 / nt:.3f} : {n2 / nt:.3f}"
            )
        else:
            print("[数据] 训练集簇位标签：合计 0（请检查数据与 mask）", file=sys.stderr)

    train_ds = KVClusterRecordDataset(train_recs, n_clusters=args.n_clusters)
    val_ds = KVClusterRecordDataset(val_recs, n_clusters=args.n_clusters)
    test_ds = KVClusterRecordDataset(test_recs, n_clusters=args.n_clusters)

    train_sampler = (
        DistributedSampler(train_ds, shuffle=True, seed=args.seed) if use_ddp else None
    )
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        collate_fn=collate_kv_batch,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_kv_batch,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_kv_batch,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model = KVClusterClassifier(
        input_dim=args.input_dim,
        embed_dim=args.embed_dim,
        num_queries=args.num_queries,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        ffn_dim=args.ffn_dim,
        n_clusters=args.n_clusters,
        n_classes=3,
    ).to(device)
    if use_ddp:
        if torch.cuda.is_available():
            model = DDP(model, device_ids=[local_rank], output_device=local_rank)
        else:
            model = DDP(model)

    raw_model = model.module if use_ddp else model

    eff_lr = float(args.lr)
    if use_ddp and not args.no_ddp_linear_lr_scale:
        eff_lr *= float(world_size)
        if is_main:
            print(f"[DDP] Linear scaling: lr = {args.lr:g} × {world_size} = {eff_lr:g}")
    setattr(args, "effective_lr", eff_lr)

    alpha = _parse_class_alpha(args.class_alpha, device)
    loss_fn = _make_loss_fn(args.loss_type, alpha, args.focal_gamma)
    if is_main:
        print(
            f"[损失] loss_type={args.loss_type} gamma={args.focal_gamma} "
            f"class_alpha={args.class_alpha}"
        )

    optimizer = torch.optim.AdamW(
        raw_model.parameters(), lr=eff_lr, weight_decay=args.weight_decay
    )
    steps_per_epoch = max(len(train_loader), 1)
    total_steps = args.epochs * steps_per_epoch
    scheduler = _build_lr_scheduler(
        optimizer,
        name=args.lr_scheduler,
        eff_lr=eff_lr,
        total_steps=total_steps,
        lr_linear_min=args.lr_linear_min,
    )

    wandb_run = None
    if is_main and args.wandb:
        try:
            import wandb
        except ImportError:
            print("[警告] 未安装 wandb，跳过。pip install wandb", file=sys.stderr)
        else:
            wandb_run = wandb.init(
                project=args.wandb_project,
                name=args.wandb_run_name or None,
                config=vars(args),
            )

    stop_metric = args.early_stop_metric
    best_score: float = float("inf") if stop_metric == "val_loss" else -1.0e9
    patience = 0
    best_path = out_dir / "checkpoint_best.pt"

    try:
        for epoch in range(1, args.epochs + 1):
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            tr_loss = train_one_epoch(
                model, train_loader, optimizer, scheduler, loss_fn, device
            )
            if use_ddp:
                t = torch.tensor([tr_loss], device=device, dtype=torch.float32)
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
                tr_loss = float((t / world_size).item())

            if use_ddp:
                dist.barrier()

            val_metrics: Optional[Dict[str, Any]] = None
            if is_main:
                val_metrics = evaluate(raw_model, val_loader, loss_fn, device)
                lr_now = optimizer.param_groups[0]["lr"]
                print(
                    f"Epoch {epoch}/{args.epochs} | train_loss={tr_loss:.4f} | "
                    f"val_loss={val_metrics['loss']:.4f} | val_macro_f1={val_metrics['macro_f1']:.4f} | "
                    f"val_bad_f1={val_metrics['bad_cluster_f1']:.4f} | "
                    f"val_q_acc={val_metrics['question_all_correct_acc']:.4f} | "
                    f"val_bad_P={val_metrics['bad_cluster_precision']:.4f} R={val_metrics['bad_cluster_recall']:.4f} | "
                    f"lr={lr_now:.2e}"
                )
                log_payload = {
                    "epoch": epoch,
                    "train/loss": tr_loss,
                    "val/loss": val_metrics["loss"],
                    "val/macro_f1": val_metrics["macro_f1"],
                    "val/question_all_correct_acc": val_metrics["question_all_correct_acc"],
                    "val/bad_cluster_precision": val_metrics["bad_cluster_precision"],
                    "val/bad_cluster_recall": val_metrics["bad_cluster_recall"],
                    "val/bad_cluster_f1": val_metrics["bad_cluster_f1"],
                    "lr": lr_now,
                }
                for k, v in val_metrics["per_class"].items():
                    log_payload[f"val/{k}"] = v
                if wandb_run is not None:
                    wandb_run.log(log_payload)

                if stop_metric == "val_loss":
                    cur = float(val_metrics["loss"])
                    improved = cur < best_score
                else:
                    cur = _metric_value(val_metrics, stop_metric)
                    improved = cur > best_score
                if improved:
                    best_score = cur
                    patience = 0
                    torch.save(
                        {
                            "model_state": raw_model.state_dict(),
                            "epoch": epoch,
                            "best_val_score": best_score,
                            "early_stop_metric": stop_metric,
                            "best_val_macro_f1": val_metrics["macro_f1"],
                            "best_val_bad_cluster_f1": val_metrics["bad_cluster_f1"],
                            "args": vars(args),
                            "class_alpha": alpha.detach().cpu().tolist(),
                            "loss_type": args.loss_type,
                            "focal_gamma": args.focal_gamma,
                        },
                        best_path,
                    )
                    print(
                        f"  → 保存最佳 checkpoint（{stop_metric}={best_score:.4f}） -> {best_path}"
                    )
                else:
                    patience += 1

            stop_flag = torch.zeros(1, device=device, dtype=torch.int32)
            if is_main:
                if val_metrics is not None and patience >= args.early_stop_patience:
                    stop_flag.fill_(1)
                    print(f"早停：{args.early_stop_patience} epoch 无提升（监控 {stop_metric}）")
            if use_ddp:
                dist.broadcast(stop_flag, src=0)
            if use_ddp:
                dist.barrier()
            if int(stop_flag.item()) != 0:
                break

        if is_main and best_path.is_file():
            ckpt = torch.load(best_path, map_location=device, weights_only=False)
            raw_model.load_state_dict(ckpt["model_state"])
            test_metrics = evaluate(raw_model, test_loader, loss_fn, device)
            print(
                f"[测试集] loss={test_metrics['loss']:.4f} macro_f1={test_metrics['macro_f1']:.4f} "
                f"bad_f1={test_metrics['bad_cluster_f1']:.4f} "
                f"q_acc={test_metrics['question_all_correct_acc']:.4f} "
                f"bad_P={test_metrics['bad_cluster_precision']:.4f} "
                f"bad_R={test_metrics['bad_cluster_recall']:.4f} "
                f"{test_metrics['per_class']}"
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "test/loss": test_metrics["loss"],
                        "test/macro_f1": test_metrics["macro_f1"],
                        "test/question_all_correct_acc": test_metrics["question_all_correct_acc"],
                        "test/bad_cluster_precision": test_metrics["bad_cluster_precision"],
                        "test/bad_cluster_recall": test_metrics["bad_cluster_recall"],
                        "test/bad_cluster_f1": test_metrics["bad_cluster_f1"],
                        **{f"test/{k}": v for k, v in test_metrics["per_class"].items()},
                    }
                )
            torch.save(
                {**ckpt, "test_metrics": test_metrics},
                out_dir / "checkpoint_best_with_test.pt",
            )

    finally:
        if wandb_run is not None:
            wandb_run.finish()
        if use_ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
