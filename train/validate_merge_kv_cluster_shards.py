#!/usr/bin/env python3
"""
检查 KV 簇采集生成的 shard_*.pt 是否符合训练预期，并合并为单个 .pt。

采集脚本写入格式：torch.save(List[Dict], path)，每条 record 含：
  question_id, source_index, cluster_ks, labels, cluster_mask, baseline_correct
  多进程时另有 worker_id。

默认合并目录下全部 shard_*.pt。多任务合并若 id 重复：可加 --reindex-sequential 重排为 0..N-1，
或 --allow_duplicate_source_index 仅取消跨文件重复告警。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch

# 与 collect_kv_cluster_data._run_collection_inner 中 record 一致
_REQUIRED_KEYS = (
    "question_id",
    "source_index",
    "cluster_ks",
    "labels",
    "cluster_mask",
    "baseline_correct",
)
_OPTIONAL_KEYS = ("worker_id",)


def _discover_pt_files(data_dir: Path, pattern: Optional[str]) -> List[Path]:
    if pattern:
        files = sorted(data_dir.glob(pattern))
    else:
        # 默认：目录下全部 shard_*.pt（含 shard_arc410.pt、shard_gsm8k1032.pt 等）
        files = sorted(data_dir.glob("shard_*.pt"))
    return [p for p in files if p.is_file()]


def _infer_task_tag_from_shard_name(path: Path) -> str:
    """从 shard_arc410.pt → arc；shard_gsm8k1032.pt → gsm8k（去掉末尾数字）。"""
    stem = path.stem
    if not stem.startswith("shard_"):
        return ""
    body = stem[len("shard_") :]
    return re.sub(r"\d+$", "", body) or body


def _validate_one_record(
    rec: Dict[str, Any],
    idx: str,
    k_expected: Optional[int],
) -> List[str]:
    errs: List[str] = []
    for k in _REQUIRED_KEYS:
        if k not in rec:
            errs.append(f"{idx}: 缺少键 {k!r}")
    if errs:
        return errs

    try:
        qid = int(rec["question_id"])
        src = int(rec["source_index"])
    except (TypeError, ValueError) as e:
        errs.append(f"{idx}: question_id/source_index 非整数: {e}")
        return errs

    cks = rec["cluster_ks"]
    if not isinstance(cks, list) or len(cks) == 0:
        errs.append(f"{idx}: cluster_ks 应为非空 list")
    else:
        for j, t in enumerate(cks):
            if not isinstance(t, torch.Tensor):
                errs.append(f"{idx}: cluster_ks[{j}] 应为 torch.Tensor")
                break
            if t.dim() != 2 or t.shape[0] < 1:
                errs.append(f"{idx}: cluster_ks[{j}] 形状异常 {tuple(t.shape)}")

    lab = rec["labels"]
    if isinstance(lab, torch.Tensor):
        lt = lab.long().view(-1)
    else:
        lt = torch.tensor(lab, dtype=torch.long).view(-1)

    cm = rec["cluster_mask"]
    if isinstance(cm, torch.Tensor):
        m = cm.bool().view(-1)
    else:
        m = torch.tensor(cm, dtype=torch.bool).view(-1)

    if lt.numel() != m.numel():
        errs.append(f"{idx}: labels 长度 {lt.numel()} != cluster_mask 长度 {m.numel()}")
    if isinstance(cks, list) and len(cks) != lt.numel():
        errs.append(f"{idx}: len(cluster_ks)={len(cks)} != len(labels)={lt.numel()}")

    if k_expected is not None and lt.numel() != k_expected:
        errs.append(f"{idx}: 簇数 {lt.numel()} != 预期 k={k_expected}")

    if not isinstance(rec["baseline_correct"], bool):
        errs.append(f"{idx}: baseline_correct 应为 bool")

    for ok in _OPTIONAL_KEYS:
        if ok in rec and ok == "worker_id":
            try:
                int(rec["worker_id"])
            except (TypeError, ValueError):
                errs.append(f"{idx}: worker_id 应为整数")

    return errs


def validate_and_merge(
    data_dir: Path,
    out_path: Path,
    *,
    k_expected: Optional[int],
    pattern: Optional[str],
    sort_by: str,
    allow_duplicate_source_index: bool = False,
    inject_task_from_shard_filename: bool = False,
    reindex_sequential: bool = False,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    paths = _discover_pt_files(data_dir, pattern)
    if not paths:
        raise SystemExit(
            f"未找到 .pt 文件: {data_dir}（可用 --pattern 指定，如 'shard_mbpp_w*.pt'）"
        )

    all_errs: List[str] = []
    merged: List[Dict[str, Any]] = []
    seen_source: Set[int] = set()

    print(f"[info] 将加载 {len(paths)} 个文件:")
    for p in paths:
        print(f"  - {p.name}")

    for p in paths:
        obj = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(obj, dict) and "records" in obj:
            rows = obj["records"]
        elif isinstance(obj, list):
            rows = obj
        else:
            all_errs.append(f"{p.name}: 根对象应为 list 或 {{'records': list}}，得到 {type(obj)}")
            continue

        task_tag = _infer_task_tag_from_shard_name(p) if inject_task_from_shard_filename else ""
        for i, rec in enumerate(rows):
            if not isinstance(rec, dict):
                all_errs.append(f"{p.name}[{i}]: 元素应为 dict，得到 {type(rec)}")
                continue
            if task_tag and not (rec.get("task") or rec.get("dataset")):
                rec = dict(rec)
                rec["task"] = task_tag
            tag = f"{p.name}#{i}"
            errs = _validate_one_record(rec, tag, k_expected)
            all_errs.extend(errs)
            if not errs:
                merged.append(rec)

        # 文件内 source_index 重复检查
        srcs = [int(r["source_index"]) for r in rows if isinstance(r, dict) and "source_index" in r]
        if len(srcs) != len(set(srcs)):
            all_errs.append(f"{p.name}: 文件内 source_index 存在重复")

    skip_cross_dup = allow_duplicate_source_index or reindex_sequential
    if not skip_cross_dup:
        for r in merged:
            s = int(r["source_index"])
            if s in seen_source:
                all_errs.append(f"合并后 source_index={s} 重复（跨文件）")
            seen_source.add(s)

    if sort_by == "source_index":
        merged.sort(key=lambda r: int(r["source_index"]))
    elif sort_by == "question_id":
        merged.sort(key=lambda r: int(r["question_id"]))
    # sort_by == "none": 保持各文件顺序拼接

    if reindex_sequential:
        for i, r in enumerate(merged):
            r["question_id"] = int(i)
            r["source_index"] = int(i)
        print(
            f"[info] 已重分配全局连续 ID：question_id / source_index = 0 .. {len(merged) - 1}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged, out_path)

    return merged, all_errs


def main() -> None:
    ap = argparse.ArgumentParser(description="校验并合并 KV cluster shard .pt")
    ap.add_argument(
        "--data_dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "mbpp_0",
        help="含 shard_*.pt 的目录",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="合并输出路径（默认 data_dir/kv_cluster_merged.pt）",
    )
    ap.add_argument(
        "--k",
        type=int,
        default=None,
        metavar="K",
        help="预期簇数（与采集 --kv_cluster_n 一致，如 20）；不填则不校验长度",
    )
    ap.add_argument(
        "--pattern",
        type=str,
        default=None,
        help="仅合并匹配 glob（相对 data_dir），如 shard_mbpp_w*.pt",
    )
    ap.add_argument(
        "--sort-by",
        choices=("source_index", "question_id", "none"),
        default="source_index",
        help="合并后排序方式（多进程按 source_index 最稳）",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="存在校验错误时以非零退出码退出",
    )
    ap.add_argument(
        "--allow_duplicate_source_index",
        action="store_true",
        help="允许多个 shard 合并后出现相同 source_index（不同任务各自编号时常需开启）",
    )
    ap.add_argument(
        "--inject_task_from_shard_filename",
        action="store_true",
        help="若 record 无 task/dataset，则从文件名推断并写入 task（如 shard_arc410.pt → arc）",
    )
    ap.add_argument(
        "--reindex-sequential",
        action="store_true",
        help="合并并排序后，将每条 question_id 与 source_index 重设为 0..N-1（多 shard 跨文件 id 撞车时用；隐含允许跨文件重复）",
    )
    args = ap.parse_args()

    data_dir = args.data_dir.resolve()
    if not data_dir.is_dir():
        print(f"[error] 目录不存在: {data_dir}", file=sys.stderr)
        raise SystemExit(1)

    out_path = args.out
    if out_path is None:
        out_path = data_dir / "kv_cluster_merged.pt"
    else:
        out_path = out_path.resolve()

    merged, errs = validate_and_merge(
        data_dir,
        out_path,
        k_expected=args.k,
        pattern=args.pattern,
        sort_by=args.sort_by,
        allow_duplicate_source_index=args.allow_duplicate_source_index,
        inject_task_from_shard_filename=args.inject_task_from_shard_filename,
        reindex_sequential=args.reindex_sequential,
    )

    print(f"\n[summary] 合并后共 {len(merged)} 条 → {out_path}")
    if errs:
        print(f"\n[warn] 校验问题 {len(errs)} 条（前 30 条）:")
        for e in errs[:30]:
            print(f"  - {e}")
        if len(errs) > 30:
            print(f"  ... 另有 {len(errs) - 30} 条")
        if args.strict:
            raise SystemExit(1)
    else:
        print("[ok] 抽样字段检查通过（必填键、tensor 形状与簇数一致）")


if __name__ == "__main__":
    main()
