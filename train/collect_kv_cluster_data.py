"""
使用 HuggingFace Qwen（如 Qwen3-4B）跑 LatentMAS 前缀 KV，再调用 kv_cluster_ablation 逐簇删 KV + Judger，
按 training_plan.md 三分类规则生成训练 shard（cluster_ks + labels），写入 LatentMAS/data/。

聚类划分与消融共用 run_kv_cluster_ablation_judger 返回的 slice_labels（不二次调用 compute_slice_cluster_labels）。
每条成功样本的 meta 与对应 shard 在同一 flush 批次落盘；断点续跑以 shard 条数、source_index 与 .kv_collect_resume*.json 为准。

--file_tag（默认从 --task 派生，如 gsm8k / medqa）会把输出命名为 shard_{tag}_*.pt、{tag}_meta*.jsonl、.kv_collect_resume_{tag}*.json，
同一 data_out_dir 可并行跑不同数据集而不互相覆盖。训练/评估请传 --shard_file_tag 与采集时一致。
传空字符串 --file_tag= 则使用旧版无前缀命名（shard_0000.pt 等）。

多卡/多进程（--num_workers>1）：
  每个进程各自加载一份 HF 模型；通过 --gpus 指定「当前可见」的 CUDA 逻辑编号（如 --gpus 0,1），进程按 round-robin 分配。
  若环境变量 CUDA_VISIBLE_DEVICES 只映射了部分物理卡，PyTorch 里仍从 0 编号；要用物理 GPU 2、3 时常写 CUDA_VISIBLE_DEVICES=2,3 且 --gpus 0,1。
  任务划分由 --worker_partition 决定：chunk=连续分段（默认，如 3000 条 4 进程为 0–749|750–1499|1500–2249|2250–2999），
  stripe=按下标轮转（0,4,8|1,5,9|…），互不重叠、无重复。
  有 tag 时每进程一个 shard_{tag}_w{wid}.pt（整次运行内反复覆盖写入、内容累计）；{tag}_meta_w{wid}.jsonl；无 tag 时为 shard_w{wid}.pt、meta_w{wid}.jsonl。
  question_id=全局 source_index（与全数据集中下标一致；可用 --start_index / --end_index 或 --start_index + --max_samples 截取子区间）。
  --num_workers>1 且 --no_resume 时会对 data_out_dir 做强校验：不得存在与本 tag 冲突的 shard/meta/resume（无 tag 时仍检查整目录历史文件）。

防崩溃：
  --flush_every N 控制每处理 N 条样本后立即落盘（默认 1，即每条都写），.pt 文件采用原子写入（先写 .tmp 再 rename），
  避免程序中断时丢失已处理但未落盘的数据。

示例：
  cd LatentMAS
  python train/collect_kv_cluster_data.py --model_name Qwen/Qwen3-4B --task gsm8k --max_samples 400 \\
    --data_out_dir data --latent_steps 80 --kv_cluster_n 20 --ablation_scope refiner --device cuda

  # 只采全集中下标 [1200, 2000)（800 条），meta/shard 里 source_index 为全局下标：
  python train/collect_kv_cluster_data.py ... --start_index 1200 --end_index 2000 --no_resume
  # 或：从 1200 起再采 800 条：--start_index 1200 --max_samples 800

  # 2 张 A800 上 4 进程并行（每卡 2 进程，每进程约 11.5GB 显存）
  python train/collect_kv_cluster_data.py ... --num_workers 4 --gpus 0,1 --no_resume

  # 2 张 A800 上 6 进程并行
  python train/collect_kv_cluster_data.py ... --num_workers 6 --gpus 0,1 --no_resume
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from data import (
    load_apps,
    load_arc_challenge,
    load_arc_easy,
    load_gpqa_diamond,
    load_gpqa_extended_excluding_diamond,
    load_gsm8k,
    load_humanevalplus,
    load_kodcode,
    load_math,
    load_mbpp,
    load_mbppplus,
    load_medqa,
    load_openbookqa,
    load_strategyqa,
    load_triviaqa,
)
from kv_cluster_ablation import resolve_slice_for_scope, run_kv_cluster_ablation_judger
from kv_cluster_viz import (
    _bhsd_swap_if_needed,
    _layer_key,
    get_true_kv_seq_len,
)
from methods.latent_mas import LatentMASMethod
from models import ModelWrapper
from train.dataset import load_shard_records
from train.kv_extract import extract_cluster_k, global_indices_for_cluster
from train.utils import assign_label
from utils import auto_device, set_seed


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _sanitize_task_name(task: str) -> str:
    s = re.sub(r"[^\w\-.]+", "_", task.strip()).strip("_")
    return s if s else "data"


def _validate_gpu_ids_for_multiprocess(gpu_ids: List[int]) -> None:
    """
    --gpus 传入的是「当前进程可见」的 CUDA 逻辑编号（0 起），与 nvidia-smi 上的物理编号不一定相同。
    若设置了 CUDA_VISIBLE_DEVICES，PyTorch 只会看到子集，编号从 0 重新计数。
    """
    if not gpu_ids:
        print("[error] --gpus 解析结果为空", file=sys.stderr)
        raise SystemExit(2)
    if not torch.cuda.is_available():
        print("[error] 多进程采集需要 CUDA，但未检测到可用 GPU", file=sys.stderr)
        raise SystemExit(2)
    n = torch.cuda.device_count()
    invalid = sorted({g for g in gpu_ids if g < 0 or g >= n})
    if not invalid:
        return
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    lines = [
        f"[error] --gpus 含无效编号 {invalid}：当前仅能使用 cuda:0～cuda:{n - 1}（可见 GPU 共 {n} 张）。",
        "说明：`--gpus` 是 PyTorch 逻辑设备号，不是节点上 nvidia-smi 的物理 GPU 序号。",
    ]
    if cvd != "":
        lines.append(
            f"  已设置 CUDA_VISIBLE_DEVICES={cvd!r}，"
            "可见卡从 0 开始编号；若只想用物理 GPU 2、3，请设 CUDA_VISIBLE_DEVICES=2,3 并配合 --gpus 0,1。"
        )
    else:
        lines.append(
            "  若本机可见 GPU 少于 4 张，则不存在 cuda:2 / cuda:3。"
        )
    lines.append(
        "  示例：export CUDA_VISIBLE_DEVICES=2,3 && python ... --gpus 0,1 --num_workers 4 ..."
    )
    print("\n".join(lines), file=sys.stderr)
    raise SystemExit(2)


def _parse_gpu_ids(gpus_str: str) -> List[int]:
    """解析 --gpus 参数，如 '0,1' -> [0, 1]"""
    ids = []
    for s in gpus_str.split(","):
        s = s.strip()
        if s:
            ids.append(int(s))
    return ids if ids else [0]


def _atomic_torch_save(obj: Any, path: Path) -> None:
    """原子写入：先写临时文件再 rename，防止写一半崩溃导致文件损坏。"""
    tmp_fd, tmp_path = tempfile.mkstemp(
        dir=str(path.parent), suffix=".tmp", prefix=path.stem + "_"
    )
    try:
        os.close(tmp_fd)
        torch.save(obj, tmp_path)
        os.replace(tmp_path, str(path))
    except BaseException:
        # 写入失败时清理临时文件
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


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
    if task in ("gpqa_extended", "gpqa_extended_nd", "gpqa_no_diamond"):
        return list(load_gpqa_extended_excluding_diamond(split=split))
    if task == "mbpp":
        return list(load_mbpp(split=split))
    if task == "mbppplus":
        return list(load_mbppplus(split=split))
    if task == "arc_easy":
        return list(load_arc_easy(split=split))
    if task == "arc_challenge":
        return list(load_arc_challenge(split=split))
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
    if task in ("openbookqa", "obqa"):
        return list(load_openbookqa(split=split))
    raise ValueError(
        f"不支持 task={task}，请使用 gsm8k / gpqa / gpqa_extended / mbpp / mbppplus / "
        "humanevalplus / medqa / kodcode / math / triviaqa / strategyqa / apps / "
        "openbookqa / arc_easy / arc_challenge 等"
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


# ---------------------------------------------------------------------------
# 断点续跑
# ---------------------------------------------------------------------------

def _resume_json_path(
    data_out: Path,
    worker_id: Optional[int] = None,
    file_tag: str = "",
) -> Path:
    ft = (file_tag or "").strip()
    if not ft:
        if worker_id is None:
            return data_out / ".kv_collect_resume.json"
        return data_out / f".kv_collect_resume_w{worker_id}.json"
    if worker_id is None:
        return data_out / f".kv_collect_resume_{ft}.json"
    return data_out / f".kv_collect_resume_{ft}_w{worker_id}.json"


def _read_next_source_index(
    data_out: Path,
    existing_records: List[Dict[str, Any]],
    worker_id: Optional[int] = None,
    file_tag: str = "",
) -> int:
    """shard 中最大 source_index+1 与进度文件取 max，避免 meta 超前于 shard 时漏采。"""
    from_records = 0
    if existing_records:
        if all("source_index" in r for r in existing_records):
            from_records = max(int(r["source_index"]) for r in existing_records) + 1
        else:
            from_records = len(existing_records)
    p = _resume_json_path(data_out, worker_id, file_tag)
    from_prog = 0
    if p.is_file():
        try:
            from_prog = int(json.loads(p.read_text(encoding="utf-8"))["next_source_index"])
        except (json.JSONDecodeError, KeyError, ValueError, TypeError):
            pass
    return max(from_records, from_prog)


def _write_next_source_index(
    data_out: Path,
    next_si: int,
    worker_id: Optional[int] = None,
    file_tag: str = "",
) -> None:
    p = _resume_json_path(data_out, worker_id, file_tag)
    p.write_text(json.dumps({"next_source_index": int(next_si)}), encoding="utf-8")


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------

def _validate_per_cluster_alignment(
    ab: Dict[str, Any],
    labels_t: torch.Tensor,
    slice_start: int,
    slice_len: int,
) -> None:
    """确保 ablation 的 per_cluster 与 slice_labels 一一对应，避免 cluster_id 错配。"""
    k_fitted = int(ab["n_clusters_fitted"])
    pcs: List[Dict[str, Any]] = ab["per_cluster"]
    if len(pcs) != k_fitted:
        raise ValueError(
            f"len(per_cluster)={len(pcs)} 与 n_clusters_fitted={k_fitted} 不一致"
        )
    ids = [int(pc["cluster_id"]) for pc in pcs]
    if ids != list(range(k_fitted)):
        raise ValueError(f"cluster_id 须为 0..{k_fitted - 1} 连续，得到 {ids}")
    lt = labels_t.long().view(-1)
    if int(lt.numel()) != int(slice_len):
        raise ValueError(f"slice_labels 长度 {lt.numel()} != slice_len {slice_len}")
    for cid in range(k_fitted):
        pc = pcs[cid]
        n_lbl = int((lt == cid).sum().item())
        idxs = global_indices_for_cluster(lt, slice_start, slice_len, cid)
        if len(idxs) != n_lbl:
            raise ValueError(f"簇 {cid}: global_indices 长度与 label 计数不一致")
        n_pc = int(pc["num_tokens_removed"])
        if n_pc != n_lbl:
            raise ValueError(
                f"簇 {cid}: num_tokens_removed={n_pc} 与 slice 内该簇 token 数 {n_lbl} 不一致"
            )
        if bool(pc.get("skipped")) != (n_lbl == 0):
            raise ValueError(
                f"簇 {cid}: skipped={pc.get('skipped')} 与 token 数 {n_lbl} 矛盾"
            )


_SHARD_SINGLE = re.compile(r"^shard_\d{4}\.pt$")


def _meta_path_for_worker(
    data_out: Path, meta_name: str, worker_id: Optional[int], file_tag: str
) -> Path:
    ft = (file_tag or "").strip()
    if worker_id is None:
        if ft:
            return data_out / f"{ft}_{meta_name}"
        return data_out / meta_name
    if ft:
        return data_out / f"{ft}_meta_w{worker_id}.jsonl"
    return data_out / f"meta_w{worker_id}.jsonl"


def _glob_existing_shards(
    data_out: Path, worker_id: Optional[int], file_tag: str
) -> List[Path]:
    ft = (file_tag or "").strip()
    if worker_id is None:
        if ft:
            return sorted(
                p
                for p in data_out.glob(f"shard_{ft}_*.pt")
                if re.match(rf"^shard_{re.escape(ft)}_\d{{4}}\.pt$", p.name)
            )
        return sorted(
            p for p in data_out.glob("shard_*.pt") if _SHARD_SINGLE.match(p.name)
        )
    # 新版：单文件 shard_{tag}_w{id}.pt；旧版分片：shard_{tag}_w{id}_NNNN.pt
    if ft:
        fixed = data_out / f"shard_{ft}_w{worker_id}.pt"
        legacy = [
            p
            for p in data_out.glob(f"shard_{ft}_w{worker_id}_*.pt")
            if re.match(rf"^shard_{re.escape(ft)}_w{worker_id}_\d{{4}}\.pt$", p.name)
        ]
    else:
        fixed = data_out / f"shard_w{worker_id}.pt"
        legacy = [
            p
            for p in data_out.glob(f"shard_w{worker_id}_*.pt")
            if re.match(rf"^shard_w{worker_id}_\d{{4}}\.pt$", p.name)
        ]
    out: List[Path] = []
    if fixed.is_file():
        out.append(fixed)
    out.extend(sorted(legacy))
    return sorted(set(out))


def _assert_output_dir_clean_for_multi_process(data_out: Path, file_tag: str = "") -> None:
    offenders: List[str] = []
    ft = (file_tag or "").strip()
    if ft:
        for p in sorted(data_out.glob(f"shard_{ft}_*.pt")):
            if p.is_file():
                offenders.append(str(p))
        for p in sorted(data_out.glob(f"{ft}_*.jsonl")):
            if p.is_file():
                offenders.append(str(p))
        for p in sorted(data_out.glob(f".kv_collect_resume_{ft}*")):
            if p.is_file():
                offenders.append(str(p))
    else:
        for pattern in ("shard*.pt", "meta*.jsonl", ".kv_collect_resume*"):
            for p in sorted(data_out.glob(pattern)):
                if p.is_file():
                    offenders.append(str(p))
    if offenders:
        print(
            "[error] 多进程且 --no_resume 要求 data_out_dir 为空（无历史 shard/meta/resume）。"
            "请先换目录、清空或移走下列文件后再运行：",
            file=sys.stderr,
        )
        for o in offenders:
            print(f"  - {o}", file=sys.stderr)
        raise SystemExit(3)


# ---------------------------------------------------------------------------
# 任务划分
# ---------------------------------------------------------------------------

def _build_worker_pairs(
    window: List[Dict[str, Any]],
    num_workers: int,
    partition: str,
    *,
    index_base: int = 0,
) -> List[List[Tuple[int, Dict[str, Any]]]]:
    """
    返回每个 worker 的 [(source_index, item), ...]。
    source_index = index_base + rel_idx，rel_idx 为窗口内 0..len(window)-1（与全数据集下标对齐）。
    chunk：按长度均分连续区间（默认）；stripe：rel_idx % num_workers == w。
    """
    n = len(window)
    out: List[List[Tuple[int, Dict[str, Any]]]] = [[] for _ in range(num_workers)]
    if partition == "chunk":
        for w in range(num_workers):
            lo = (w * n) // num_workers
            hi = ((w + 1) * n) // num_workers
            for rel_idx in range(lo, hi):
                out[w].append((index_base + rel_idx, window[rel_idx]))
        return out
    if partition == "stripe":
        for rel_idx in range(n):
            w = rel_idx % num_workers
            out[w].append((index_base + rel_idx, window[rel_idx]))
        return out
    raise ValueError(f"未知 worker_partition: {partition}")


# ---------------------------------------------------------------------------
# 核心采集循环
# ---------------------------------------------------------------------------

def _run_collection_inner(
    args: argparse.Namespace,
    raw: argparse.Namespace,
    method: LatentMASMethod,
    pair_list: List[Tuple[int, Dict[str, Any]]],
    data_out: Path,
    *,
    worker_id: Optional[int] = None,
    next_qid_start: int = 0,
) -> None:
    """处理 (source_index, item) 列表；多 worker 时 question_id=source_index。"""
    ws = "" if worker_id is None else f"[w{worker_id}] "
    file_tag = (getattr(args, "file_tag", "") or "").strip()
    meta_path = _meta_path_for_worker(data_out, args.meta_name, worker_id, file_tag)
    existing_shards = _glob_existing_shards(data_out, worker_id, file_tag)

    flush_every = getattr(args, "flush_every", 1)
    shard_idx = len(existing_shards)
    buf: List[Dict[str, Any]] = []
    meta_buf: List[Dict[str, Any]] = []
    # 多进程：每个 worker 只写一个 .pt，累计所有成功样本后整表保存（每次 flush 覆盖同一路径）
    aggregate: List[Dict[str, Any]] = []
    next_qid = next_qid_start
    k_target = args.kv_cluster_n
    # 追踪当前 shard 内最大 source_index，用于 flush 后更新进度
    latest_source_index: Optional[int] = None

    def flush_shard() -> None:
        nonlocal shard_idx, buf, meta_buf, latest_source_index
        if not buf:
            return
        if worker_id is None:
            if file_tag:
                path = data_out / f"shard_{file_tag}_{shard_idx:04d}.pt"
            else:
                path = data_out / f"shard_{shard_idx:04d}.pt"
            _atomic_torch_save(buf, path)
            shard_idx += 1
        else:
            aggregate.extend(buf)
            if file_tag:
                path = data_out / f"shard_{file_tag}_w{worker_id}.pt"
            else:
                path = data_out / f"shard_w{worker_id}.pt"
            _atomic_torch_save(aggregate, path)
        with meta_path.open("a", encoding="utf-8") as mf:
            for line in meta_buf:
                mf.write(json.dumps(line, ensure_ascii=False) + "\n")
        # 落盘成功后才更新进度文件
        if latest_source_index is not None:
            _write_next_source_index(data_out, latest_source_index + 1, worker_id, file_tag)
        if worker_id is None:
            print(f"{ws}[save] {path} ({len(buf)} 条) + meta {len(meta_buf)} 行")
        else:
            print(
                f"{ws}[save] {path} 累计 {len(aggregate)} 条（本批 +{len(buf)}）+ meta {len(meta_buf)} 行"
            )
        buf = []
        meta_buf = []

    for source_index, item in pair_list:
        try:
            st = method.accumulate_kv_until_judger([item])
            past = st["past_kv"]
            seg = st["segment_ends"]
            ji = st["judger_ids"]
            jm = st["judger_mask"]
            seq_len = int(get_true_kv_seq_len(past))
            sl0, sl_len = resolve_slice_for_scope(seg, seq_len, args.latent_steps, args.ablation_scope)
            if sl_len < args.min_slice_tokens:
                print(f"{ws}[skip] source_index={source_index} 切片过短 sl_len={sl_len}")
                _write_next_source_index(data_out, source_index + 1, worker_id, file_tag)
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
            _ablation_keys_required = (
                "slice_labels",
                "baseline_text",
                "slice_start",
                "slice_len",
                "clustering_layer",
                "n_clusters_fitted",
                "per_cluster",
            )
            if not isinstance(ab, dict):
                raise TypeError(
                    f"run_kv_cluster_ablation_judger 应返回 dict，得到 {type(ab)!r}"
                )
            _missing_ab = [k for k in _ablation_keys_required if k not in ab]
            if _missing_ab:
                raise RuntimeError(
                    "run_kv_cluster_ablation_judger 返回值缺少键 "
                    f"{_missing_ab}；采集训练数据需要含 slice_labels 等与 kv_cluster_ablation.py 一致的字段。\n"
                    "请将服务器上的 LatentMAS/kv_cluster_ablation.py 与当前仓库同步，并删除对应 __pycache__ 后重试。\n"
                    f"当前返回的 keys: {sorted(ab.keys())}"
                )
            baseline_text = ab["baseline_text"]
            _, ok_base, _ = method._score_item(item, baseline_text, question_idx=0)

            labels_t = ab["slice_labels"]
            slice_start = int(ab["slice_start"])
            slice_len = int(ab["slice_len"])
            li = int(ab["clustering_layer"])
            k_fitted = int(ab["n_clusters_fitted"])

            if int(sl0) != slice_start or int(sl_len) != slice_len:
                raise ValueError(
                    f"预检 slice ({sl0},{sl_len}) 与 ablation 内聚类切片 ({slice_start},{slice_len}) 不一致"
                )

            _validate_per_cluster_alignment(ab, labels_t, slice_start, slice_len)

            k0 = _layer_key(past, li)
            k0, _ = _bhsd_swap_if_needed(k0)
            feat_dim = int(k0.shape[1] * k0.shape[3])

            pcs: List[Dict[str, Any]] = ab["per_cluster"]

            cluster_ks: List[torch.Tensor] = []
            label_ints: List[int] = []
            correct_after: List[bool] = []
            token_timesteps_list: List[List[int]] = []

            for cid in range(k_fitted):
                pc = pcs[cid]
                idxs = global_indices_for_cluster(labels_t, slice_start, slice_len, cid)
                token_timesteps_list.append([int(i) + 1 for i in idxs])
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
                token_timesteps_list = token_timesteps_list[:k_target]

            is_all_neutral = bool(ok_base) and all(l == 1 for l in label_ints)

            cluster_ks, label_ints = _pad_to_k(cluster_ks, label_ints, k_target, feat_dim)
            while len(correct_after) < k_target:
                correct_after.append(bool(ok_base))
            correct_after = correct_after[:k_target]

            if is_all_neutral:
                if random.random() > args.neutral_keep_prob:
                    print(f"{ws}[skip] source_index={source_index} 全中性（随机丢弃）")
                    _write_next_source_index(data_out, source_index + 1, worker_id, file_tag)
                    continue

            cluster_mask = torch.tensor(
                [True] * min(k_fitted, k_target) + [False] * max(0, k_target - k_fitted),
                dtype=torch.bool,
            )

            if worker_id is not None:
                qid = source_index
            else:
                qid = next_qid

            record = {
                "question_id": qid,
                "source_index": source_index,
                **({"worker_id": int(worker_id)} if worker_id is not None else {}),
                "cluster_ks": cluster_ks,
                "labels": torch.tensor(label_ints, dtype=torch.long),
                "cluster_mask": cluster_mask,
                "baseline_correct": bool(ok_base),
            }
            meta_line = {
                "question_id": qid,
                "source_index": source_index,
                **({"worker_id": int(worker_id)} if worker_id is not None else {}),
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
                "token_timesteps": token_timesteps_list,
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
            meta_buf.append(meta_line)
            latest_source_index = source_index
            if worker_id is None:
                next_qid += 1

            # 满 shard_size 或达到 flush_every 阈值就立即落盘
            if len(buf) >= args.shard_size:
                flush_shard()
            elif flush_every > 0 and len(buf) >= flush_every:
                flush_shard()

            print(
                f"{ws}[ok] question_id={qid} source_index={source_index} "
                f"labels={label_ints[: min(8, len(label_ints))]}..."
            )

        except Exception as e:
            print(f"{ws}[error] source_index={source_index} {e}", file=sys.stderr)
            continue

    # 处理完毕，flush 剩余
    flush_shard()
    print(f"{ws}[done] meta -> {meta_path}")


# ---------------------------------------------------------------------------
# 多进程入口
# ---------------------------------------------------------------------------

def _parallel_entry(
    worker_id: int,
    num_workers: int,
    args_dict: Dict[str, Any],
    pairs: List[Tuple[int, Dict[str, Any]]],
    gpu_id: int,
) -> None:
    """子进程入口（spawn）；各自加载完整模型到指定 GPU。"""
    args = argparse.Namespace(**args_dict)
    set_seed(args.seed + worker_id)
    random.seed(args.seed + worker_id)

    raw = _build_args_ns(args)
    raw.latent_steps = args.latent_steps
    raw.prompt = args.prompt
    raw.kv_cluster_n = args.kv_cluster_n
    raw.kv_cluster_niter = args.kv_cluster_niter
    raw.kv_cluster_layer = args.kv_cluster_layer
    raw.kv_cluster_ablation_scope = args.ablation_scope
    raw.kv_cluster_ablation = True
    raw.generate_bs = 1

    # 使用分配的 GPU
    device_str = f"cuda:{gpu_id}"
    device = torch.device(device_str)
    if torch.cuda.is_available():
        torch.cuda.set_device(gpu_id)

    print(
        f"[w{worker_id}/{num_workers}] 加载模型 {args.model_name} → GPU {gpu_id} (cuda:{gpu_id})，"
        f"样本范围: source_index {pairs[0][0]}–{pairs[-1][0]}，共 {len(pairs)} 条"
    )
    # 覆盖 device 以便 ModelWrapper 使用正确的 GPU
    raw.device = device_str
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
    data_out = Path(args.data_out_dir)
    data_out.mkdir(parents=True, exist_ok=True)
    _run_collection_inner(
        args,
        raw,
        method,
        pairs,
        data_out,
        worker_id=worker_id,
        next_qid_start=0,
    )


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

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
    p.add_argument(
        "--start_index",
        type=int,
        default=0,
        metavar="I",
        help="在全数据集中的起始下标（含）。例如与 --end_index 2000 配合可采 [1200,2000)。默认 0。",
    )
    p.add_argument(
        "--end_index",
        type=int,
        default=None,
        metavar="J",
        help="在全数据集中的结束下标（不含）。若指定则截取 full_ds[start_index:end_index]，不再用 --max_samples 决定窗口长度。",
    )
    p.add_argument(
        "--max_samples",
        type=int,
        default=50,
        help="未指定 --end_index 时：从 start_index 起最多采样条数；<=0 表示从 start_index 一直到数据集末尾。",
    )
    p.add_argument("--data_out_dir", type=str, default=str(_ROOT / "data"))
    p.add_argument("--shard_size", type=int, default=500, help="每个 shard_*.pt 最多多少条")
    p.add_argument("--meta_name", type=str, default="kv_cluster_train_meta.jsonl")
    p.add_argument(
        "--file_tag",
        type=str,
        default=None,
        metavar="TAG",
        help="输出文件名标签（shard_{tag}_*.pt、{tag}_*meta*.jsonl、.kv_collect_resume_{tag}*.json）；"
        "默认从 --task 派生；传空字符串则为旧版无前缀命名（与多数据集同目录时请用默认或显式 tag）",
    )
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
    p.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="并行进程数（每进程一份 HF 模型）。>1 时按 --worker_partition 划分样本；需配合 --no_resume；"
        "有 --file_tag 时为 shard_{tag}_w{wid}.pt（每 worker 单文件累计）/ {tag}_meta_w{wid}.jsonl，否则为 shard_w{wid}.pt / meta_w{wid}.jsonl",
    )
    p.add_argument(
        "--gpus",
        type=str,
        default="0,1",
        help="当前进程「可见」的 CUDA 逻辑编号，逗号分隔（如 0,1），与 nvidia-smi 物理序号可能不同；",
    )
    p.add_argument(
        "--flush_every",
        type=int,
        default=1,
        help="每处理多少条样本后立即落盘（默认 1=每条都写，防崩溃丢数据）。"
        "设为 0 则仅在达到 shard_size 时落盘（旧行为，有丢数据风险）",
    )
    p.add_argument(
        "--no_resume",
        action="store_true",
        help="不从已有 shard 续跑；多进程时必须指定",
    )
   
    p.add_argument(
        "--worker_partition",
        type=str,
        choices=("stripe", "chunk"),
        default="chunk",
        help="多进程时样本划分：chunk=连续均分（默认）；stripe=按下标轮转。source_index 为全数据集全局下标（受 --start_index 影响）。",
    )
    args = p.parse_args()
    if args.file_tag is None:
        args.file_tag = _sanitize_task_name(args.task)
    else:
        s = str(args.file_tag).strip()
        args.file_tag = "" if s == "" else _sanitize_task_name(s)
    if args.use_vllm:
        print(
            "[error] KV 采集不支持 vLLM，请去掉 --use_vllm。",
            file=sys.stderr,
        )
        raise SystemExit(2)
    if args.num_workers < 1:
        print("[error] --num_workers 须 >= 1", file=sys.stderr)
        raise SystemExit(2)
    if args.num_workers > 1 and not args.no_resume:
        print(
            "[error] --num_workers>1 时必须加 --no_resume（多进程与单文件断点续跑不兼容；请使用空 data_out_dir）",
            file=sys.stderr,
        )
        raise SystemExit(2)
    set_seed(args.seed)
    random.seed(args.seed)

    gpu_ids = _parse_gpu_ids(args.gpus)
    if args.num_workers > 1:
        _validate_gpu_ids_for_multiprocess(gpu_ids)

    data_out = Path(args.data_out_dir)
    data_out.mkdir(parents=True, exist_ok=True)

    full_ds = _load_dataset(
        args.task,
        args.split,
        triviaqa_subset=args.triviaqa_subset,
    )
    n_all = len(full_ds)
    start = int(args.start_index)
    if start < 0:
        print("[error] --start_index 须 >= 0", file=sys.stderr)
        raise SystemExit(2)
    if start >= n_all:
        print(
            f"[error] --start_index={start} 超出数据集长度 {n_all}",
            file=sys.stderr,
        )
        raise SystemExit(2)

    if args.end_index is not None:
        end = min(int(args.end_index), n_all)
        if end <= start:
            print(
                f"[error] 有效 --end_index={end} 须大于 --start_index={start}",
                file=sys.stderr,
            )
            raise SystemExit(2)
        window = full_ds[start:end]
    else:
        if args.max_samples <= 0:
            window = full_ds[start:]
        else:
            take = min(int(args.max_samples), n_all - start)
            if take <= 0:
                print(
                    f"[error] 从 start_index={start} 起无可用样本（len={n_all}）",
                    file=sys.stderr,
                )
                raise SystemExit(2)
            window = full_ds[start : start + take]

    index_base = start
    if not window:
        print(
            "[error] 当前窗口为空（请检查 --start_index / --end_index / --max_samples）",
            file=sys.stderr,
        )
        raise SystemExit(2)
    last_exclusive = index_base + len(window)
    print(
        f"[dataset] 全集 {n_all} 条；本窗口下标 [{index_base}, {last_exclusive})，共 {len(window)} 条"
    )

    # ===================== 多进程 =====================
    if args.num_workers > 1:
        _assert_output_dir_clean_for_multi_process(data_out, args.file_tag)
        worker_pair_lists = _build_worker_pairs(
            window,
            args.num_workers,
            args.worker_partition,
            index_base=index_base,
        )

        # 打印分配信息
        print(f"[multi] partition={args.worker_partition}, GPUs={gpu_ids}, flush_every={args.flush_every}")
        for w in range(args.num_workers):
            pairs_w = worker_pair_lists[w]
            gid = gpu_ids[w % len(gpu_ids)]
            if pairs_w:
                print(
                    f"  worker {w} → GPU {gid}, "
                    f"source_index {pairs_w[0][0]}–{pairs_w[-1][0]} ({len(pairs_w)} 条)"
                )
            else:
                print(f"  worker {w} → GPU {gid}, 无样本")

        args_dict = vars(args).copy()
        ctx = mp.get_context("spawn")
        procs: List[mp.Process] = []
        for w in range(args.num_workers):
            pairs_w = worker_pair_lists[w]
            if not pairs_w:
                continue
            gid = gpu_ids[w % len(gpu_ids)]
            proc = ctx.Process(
                target=_parallel_entry,
                args=(w, args.num_workers, args_dict, pairs_w, gid),
            )
            proc.start()
            procs.append(proc)
        for proc in procs:
            proc.join()

        # 检查是否有进程异常退出
        failed = [i for i, proc in enumerate(procs) if proc.exitcode != 0]
        if failed:
            print(
                f"[warn] 以下 worker 非零退出: {failed}；对应 shard 可能不完整，"
                f"可检查 resume 文件后重跑失败的部分。",
                file=sys.stderr,
            )

        tag_hint = args.file_tag or "（无前缀）"
        print(
            f"[done] {args.num_workers} 个 worker 已结束；file_tag={tag_hint}；"
            f"见 shard_*_w*.pt（每进程一个）与对应 meta；训练时请 --shard_file_tag 与采集 tag 一致。"
        )
        return

    # ===================== 单进程（支持断点续跑）=====================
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

    shard_tag = args.file_tag if args.file_tag else None
    try:
        try:
            existing_records = load_shard_records(str(data_out), shard_file_tag=shard_tag)
        except TypeError:
            # 与旧版 train/dataset.py（仅有 data_dir、无 shard_file_tag）兼容
            if shard_tag:
                print(
                    "[warn] load_shard_records 不支持 shard_file_tag，已忽略 tag 并合并目录下全部 shard_*.pt；"
                    "请同步 LatentMAS/train/dataset.py。",
                    file=sys.stderr,
                )
            existing_records = load_shard_records(str(data_out))
    except ValueError as e:
        print(f"[error] 读取已有 shard 失败: {e}", file=sys.stderr)
        raise SystemExit(1) from e
    
    if args.no_resume:
        if existing_records:
            print(
                "[error] 已指定 --no_resume 但 data_out_dir 中已有 shard 记录，请换目录或删除 shard 后再试。",
                file=sys.stderr,
            )
            raise SystemExit(1)
        window_offset = 0
        next_qid = 0
        rp = _resume_json_path(data_out, None, args.file_tag)
        if rp.is_file():
            rp.unlink()
    else:
        next_global = _read_next_source_index(
            data_out, existing_records, None, args.file_tag
        )
        window_offset = max(0, int(next_global) - index_base)
        if window_offset > len(window):
            window_offset = len(window)
        if existing_records:
            next_qid = max(int(r["question_id"]) for r in existing_records) + 1
        else:
            next_qid = 0

    dataset = window[window_offset:]
    if window_offset > 0:
        print(
            f"[resume] 跳过窗口内前 {window_offset} 条（next_source_index≈{index_base + window_offset}，"
            f"已有记录 {len(existing_records)}），下一条 question_id={next_qid}，待处理 {len(dataset)} 条"
        )

    pair_list = [
        (index_base + window_offset + rel_idx, dataset[rel_idx])
        for rel_idx in range(len(dataset))
    ]
    _run_collection_inner(
        args,
        raw,
        method,
        pair_list,
        data_out,
        worker_id=None,
        next_qid_start=next_qid,
    )


if __name__ == "__main__":
    mp.freeze_support()
    main()

