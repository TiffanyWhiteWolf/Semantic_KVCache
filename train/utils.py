"""划分、随机种子、指标与标注规则（training_plan.md）。"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch


def assign_label(baseline_correct: bool, correct_after_removal: bool) -> int:
    if not baseline_correct and correct_after_removal:
        return 2
    if baseline_correct and not correct_after_removal:
        return 0
    return 1


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def task_string_from_record(
    record: Dict[str, Any], default_namespace: str = ""
) -> str:
    """优先使用 record 中的 task / dataset / task_name / source，否则用 default_namespace。"""
    for k in ("task", "dataset", "task_name", "source"):
        v = record.get(k)
        if v is not None and str(v).strip():
            return str(v).strip()
    return (default_namespace or "").strip()


def record_split_uid(
    record: Dict[str, Any],
    strategy: str,
    *,
    default_namespace: str = "",
) -> int:
    """
    用于 train/val/test 划分的稳定整数 ID（与模型输入无关）。
    - question_id: 与 record['question_id'] 一致（多任务 id 重复时不宜单独使用）。
    - composite: SHA256(task|qid) 派生 63-bit 整数；需 task/dataset 或 default_namespace。
    """
    qid = int(record["question_id"])
    if strategy == "question_id":
        return qid
    if strategy != "composite":
        raise ValueError(f"未知 strategy: {strategy}")
    task = task_string_from_record(record, default_namespace)
    if not task:
        raise ValueError(
            "composite 划分需要每条样本含 task/dataset 等字段，或训练时提供 --split_default_namespace"
        )
    h = hashlib.sha256(f"{task}|{qid}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big", signed=False) & ((1 << 63) - 1)


def split_uids_from_records(
    records: Sequence[Dict[str, Any]],
    strategy: str,
    *,
    default_namespace: str = "",
) -> List[int]:
    return [
        record_split_uid(r, strategy, default_namespace=default_namespace)
        for r in records
    ]


def resolve_split_uid_strategy(
    records: Sequence[Dict[str, Any]],
    strategy: str,
    default_namespace: str,
) -> str:
    """
    auto：无重复 question_id → question_id；有重复且能区分任务（record 或 default_namespace）→ composite；否则报错。
    """
    if strategy != "auto":
        return strategy
    raw = [int(r["question_id"]) for r in records]
    if len(raw) == len(set(raw)):
        return "question_id"
    has_ns = any(task_string_from_record(r, "") for r in records) or bool(
        (default_namespace or "").strip()
    )
    if has_ns:
        return "composite"
    raise ValueError(
        "合并数据中 question_id 存在重复，且记录里无 task/dataset、也未设置 --split_default_namespace。"
        "请采集时在 record 中写入 task（或 dataset），或训练时指定 --split_default_namespace，"
        "或显式 --split_uid_strategy composite 并提供命名空间。"
    )


def split_question_ids(
    question_ids: Sequence[int],
    seed: int,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> Tuple[Set[int], Set[int], Set[int]]:
    ids = sorted(set(question_ids))
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train_set = set(ids[:n_train])
    val_set = set(ids[n_train : n_train + n_val])
    test_set = set(ids[n_train + n_val :])
    return train_set, val_set, test_set


def save_split(
    path: Path,
    train_ids: Set[int],
    val_ids: Set[int],
    test_ids: Set[int],
    seed: int,
    train_ratio: float,
    val_ratio: float,
    *,
    split_uid_strategy: str = "",
    split_default_namespace: str = "",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "seed": seed,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "train_ids": sorted(train_ids),
        "val_ids": sorted(val_ids),
        "test_ids": sorted(test_ids),
    }
    if split_uid_strategy:
        payload["split_uid_strategy"] = split_uid_strategy
    if split_default_namespace:
        payload["split_default_namespace"] = split_default_namespace
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_split(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def confusion_stats(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 3,
) -> Tuple[float, Dict[str, float], np.ndarray]:
    """
    logits: [B*k, C], targets: [B*k] long
    返回 macro-F1、per-class acc、混淆矩阵 [C,C]
    """
    pred = logits.argmax(dim=-1).cpu().numpy()
    t = targets.cpu().numpy()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for p, g in zip(pred, t):
        if 0 <= g < num_classes and 0 <= p < num_classes:
            cm[g, p] += 1

    f1s = []
    per_acc: Dict[str, float] = {}
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        support = cm[c, :].sum()
        per_acc[f"class_{c}_acc"] = float(tp / support) if support > 0 else 0.0

    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    return macro_f1, per_acc, cm


def bad_cluster_binary_metrics(
    pred: np.ndarray,
    targets: np.ndarray,
) -> Dict[str, float]:
    """
    簇级二分类：正类 = 非中性（标签 0 或 2，即 critical / dangerous）。
    pred, targets 为一维、取值 {0,1,2}。
    """
    true_bad = (targets == 0) | (targets == 2)
    pred_bad = (pred == 0) | (pred == 2)
    tp = int(np.sum(true_bad & pred_bad))
    fp = int(np.sum(~true_bad & pred_bad))
    fn = int(np.sum(true_bad & ~pred_bad))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "bad_cluster_precision": float(prec),
        "bad_cluster_recall": float(rec),
        "bad_cluster_f1": float(f1),
    }
