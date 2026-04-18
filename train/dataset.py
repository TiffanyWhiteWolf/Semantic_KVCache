"""
从 data/ 目录加载 shard_*.pt 与 meta.jsonl（training_plan.md 3.3）。
"""
from __future__ import annotations

import glob
import json
import os
import random
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
from torch.utils.data import Dataset

from train.utils import record_split_uid


def load_shard_records(
    data_dir: str,
    shard_file_tag: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    合并 data_dir 下 shard 中的记录。

    shard_file_tag:
      None 或空字符串：与旧版一致，匹配 shard_*.pt（含多进程 shard_w0_*.pt 等）。
      非空：只匹配 shard_{tag}_*.pt（采集脚本带数据集前缀时的命名，同一目录可并存 gsm8k / medqa）。
    """
    if shard_file_tag:
        pattern = os.path.join(data_dir, f"shard_{shard_file_tag}_*.pt")
    else:
        pattern = os.path.join(data_dir, "shard_*.pt")
    paths = sorted(glob.glob(pattern))
    if not paths:
        alt = sorted(glob.glob(os.path.join(data_dir, "*.pt")))
        if shard_file_tag:
            paths = [
                p
                for p in alt
                if os.path.basename(p).startswith(f"shard_{shard_file_tag}_")
            ]
        else:
            paths = [p for p in alt if os.path.basename(p).startswith("shard")]

    records: List[Dict[str, Any]] = []
    for p in paths:
        obj = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(obj, list):
            records.extend(obj)
        elif isinstance(obj, dict) and "records" in obj:
            records.extend(obj["records"])
        else:
            raise ValueError(f"无法解析 shard 文件: {p}（期望 list 或 {{records: [...]}}）")
    return records


def filter_by_question_ids(
    records: List[Dict[str, Any]],
    id_set: Set[int],
    split_uid_strategy: str = "question_id",
    split_default_namespace: str = "",
) -> List[Dict[str, Any]]:
    """
    按划分集合过滤样本。默认仅用 question_id；多任务 id 重复时应使用 composite + record_split_uid。
    """
    return [
        r
        for r in records
        if record_split_uid(r, split_uid_strategy, default_namespace=split_default_namespace)
        in id_set
    ]


def apply_neutral_undersample_train(
    records: List[Dict[str, Any]],
    n_clusters: int,
    keep_neutral_frac: float,
    seed: int,
) -> List[Dict[str, Any]]:
    """
    仅用于训练集：对 label==1（中性）的簇位随机关闭 mask，期望约保留 keep_neutral_frac 的中性位；
    0/2 类簇位不变。全簇被关掉的样本整题丢弃。验证/测试勿调用。
    """
    if keep_neutral_frac >= 1.0 - 1e-9:
        return records
    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []
    for r in records:
        r = dict(r)
        labels = _to_long_labels(r["labels"], n_clusters)
        cm = r.get("cluster_mask")
        if cm is None:
            cluster_mask = torch.ones(n_clusters, dtype=torch.bool)
        else:
            cluster_mask = cm.bool().view(-1).clone()
        for k in range(n_clusters):
            if not bool(cluster_mask[k].item()):
                continue
            if int(labels[k].item()) == 1:
                if rng.random() > keep_neutral_frac:
                    cluster_mask[k] = False
        if not bool(cluster_mask.any().item()):
            continue
        r["labels"] = labels
        r["cluster_mask"] = cluster_mask
        out.append(r)
    return out


def count_masked_cluster_labels(
    records: List[Dict[str, Any]],
    n_clusters: int,
) -> Tuple[int, int, int]:
    """
    统计 records 中所有「cluster_mask 为 True」的簇位上，标签 0/1/2 的条数（簇级样本数）。
    """
    c0 = c1 = c2 = 0
    for r in records:
        labels = _to_long_labels(r["labels"], n_clusters)
        cm = r.get("cluster_mask")
        if cm is None:
            m = torch.ones(n_clusters, dtype=torch.bool)
        else:
            m = cm.bool().view(-1)
        for k in range(n_clusters):
            if not bool(m[k].item()):
                continue
            lab = int(labels[k].item())
            if lab == 0:
                c0 += 1
            elif lab == 1:
                c1 += 1
            else:
                c2 += 1
    return c0, c1, c2


def _to_long_labels(x: Any, n_clusters: int) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x.long().view(-1)
    else:
        t = torch.tensor(x, dtype=torch.long).view(-1)
    if t.numel() != n_clusters:
        raise ValueError(f"labels 长度应为 {n_clusters}，得到 {t.numel()}")
    return t


class KVClusterRecordDataset(Dataset):
    """
    每条样本：cluster_ks (k 个 [N_i, D])、labels [k]、元信息。
    """

    def __init__(
        self,
        records: List[Dict[str, Any]],
        n_clusters: int = 20,
    ) -> None:
        self.records = records
        self.n_clusters = n_clusters

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.records[idx]
        cluster_ks = r["cluster_ks"]
        if len(cluster_ks) != self.n_clusters:
            raise ValueError(
                f"question_id={r.get('question_id')} 簇数 {len(cluster_ks)} != {self.n_clusters}"
            )
        cluster_ks_t = [c.float().cpu() if isinstance(c, torch.Tensor) else torch.tensor(c, dtype=torch.float32) for c in cluster_ks]
        labels = _to_long_labels(r["labels"], self.n_clusters)
        cm = r.get("cluster_mask")
        if cm is None:
            cluster_mask = torch.ones(self.n_clusters, dtype=torch.bool)
        else:
            cluster_mask = cm.bool().view(-1)
            if cluster_mask.numel() != self.n_clusters:
                raise ValueError(f"cluster_mask 长度应为 {self.n_clusters}")
        return {
            "question_id": int(r["question_id"]),
            "cluster_ks": cluster_ks_t,
            "labels": labels,
            "cluster_mask": cluster_mask,
            "baseline_correct": bool(r.get("baseline_correct", False)),
        }


def collate_kv_batch(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    堆叠 labels / mask，并将各簇变长 K 向量 pad 到 [B, K, max_N, D] 供模型一次 B*K 批量池化。
    cluster_token_pad_mask: [B, K, max_N]，True 表示该位置为 padding。
    """
    batch_cluster_ks = [s["cluster_ks"] for s in samples]
    labels = torch.stack([s["labels"] for s in samples], dim=0)
    bsz = len(samples)
    k = len(batch_cluster_ks[0])
    max_n = 0
    for row in batch_cluster_ks:
        for t in row:
            tn = t.shape[0] if hasattr(t, "shape") else len(t)
            max_n = max(max_n, int(tn))
    d0: Optional[int] = None
    for row in batch_cluster_ks:
        for t in row:
            tn = t.shape[0] if hasattr(t, "shape") else len(t)
            if tn > 0:
                d0 = int(t.shape[-1])
                break
        if d0 is not None:
            break
    if d0 is None:
        t0 = batch_cluster_ks[0][0]
        d0 = int(t0.shape[-1]) if hasattr(t0, "shape") else 0
    padded = torch.zeros(bsz, k, max_n, d0, dtype=torch.float32)
    pad_mask = torch.ones(bsz, k, max_n, dtype=torch.bool)
    for bi, row in enumerate(batch_cluster_ks):
        for ki, t in enumerate(row):
            tt = t.float() if isinstance(t, torch.Tensor) else torch.tensor(t, dtype=torch.float32)
            n = int(tt.shape[0])
            if n > 0:
                padded[bi, ki, :n] = tt
                pad_mask[bi, ki, :n] = False
    out: Dict[str, Any] = {
        "cluster_ks_padded": padded,
        "cluster_token_pad_mask": pad_mask,
        "labels": labels,
        "question_id": [s["question_id"] for s in samples],
    }
    out["cluster_mask"] = torch.stack([s["cluster_mask"] for s in samples], dim=0)
    return out
