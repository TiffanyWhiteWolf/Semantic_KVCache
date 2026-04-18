#!/usr/bin/env python3
"""
从 KV 簇 shard .pt 中取前若干条样本，对每题 K 个簇的向量（token 维 mean pool）做 2D 降维可视化。

--method tsne：非线性，强调局部邻域，簇常呈分离小块；全局距离不可靠。
--method pca：线性，取方差最大的方向；可看整体散布与主方向，簇可能重叠。

用法:
  python train/tsne_viz_kv_cluster_pt.py --pt data/summary/kv_cluster_merged.pt --out viz.png
  python train/tsne_viz_kv_cluster_pt.py --pt ... --method pca --out pca_kv.png
  pip install scikit-learn matplotlib
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _load_records(path: Path) -> List[Dict[str, Any]]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "records" in obj:
        return list(obj["records"])
    if isinstance(obj, list):
        return obj
    raise ValueError(f"不支持的 .pt 根类型: {type(obj)}")


def _pool_cluster_to_vec(t: torch.Tensor) -> np.ndarray:
    """[N, D] → mean over N → [D] numpy"""
    if not isinstance(t, torch.Tensor):
        t = torch.tensor(t, dtype=torch.float32)
    else:
        t = t.float()
    if t.dim() != 2:
        raise ValueError(f"cluster 期望 [N,D]，得到 {tuple(t.shape)}")
    if t.shape[0] == 0:
        return np.zeros(t.shape[1], dtype=np.float32)
    return t.mean(dim=0).cpu().numpy()


def _build_matrix_for_record(rec: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    返回 X [K, D]，颜色数组 c（簇下标 0..K-1），K。
    """
    cks = rec["cluster_ks"]
    if not isinstance(cks, list) or len(cks) == 0:
        raise ValueError("record 缺少 cluster_ks")
    vecs = [_pool_cluster_to_vec(cks[k]) for k in range(len(cks))]
    X = np.stack(vecs, axis=0)
    k = X.shape[0]
    c = np.arange(k, dtype=np.int64)
    return X, c, k


def main() -> None:
    try:
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
    except ImportError:
        print("需要 scikit-learn: pip install scikit-learn", file=sys.stderr)
        raise SystemExit(1)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser(description="KV 簇 .pt 前 N 题 PCA / t-SNE 2D 可视化")
    ap.add_argument("--pt", type=Path, required=True, help="shard 或合并后的 .pt")
    ap.add_argument("--out", type=Path, default=Path("kv_cluster_tsne.png"), help="输出图片路径")
    ap.add_argument(
        "--method",
        choices=("tsne", "pca"),
        default="tsne",
        help="pca=线性主成分；tsne=非线性流形（默认）",
    )
    ap.add_argument("--n", type=int, default=5, help="取前几条题目")
    ap.add_argument(
        "--color_by",
        choices=("cluster_index", "label"),
        default="cluster_index",
        help="cluster_index=按簇槽位 0..K-1 着色；label=按语义标签 0/1/2（若存在）",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--perplexity", type=float, default=None, help="默认自动：min(30, K-1)")
    args = ap.parse_args()

    path = args.pt.resolve()
    if not path.is_file():
        print(f"文件不存在: {path}", file=sys.stderr)
        raise SystemExit(1)

    records = _load_records(path)
    if not records:
        print("records 为空", file=sys.stderr)
        raise SystemExit(1)

    n = min(args.n, len(records))
    records = records[:n]

    ncols = min(5, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows), squeeze=False)

    for idx, rec in enumerate(records):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        X, c_idx, K = _build_matrix_for_record(rec)

        if K < 2:
            ax.text(
                0.5,
                0.5,
                f"qid={rec.get('question_id', idx)}\nK={K}，无法降维",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_axis_off()
            continue

        if args.color_by == "label" and "labels" in rec:
            lab = rec["labels"]
            if isinstance(lab, torch.Tensor):
                c_plot_arr = lab.long().view(-1).cpu().numpy()
            else:
                c_plot_arr = np.array(lab, dtype=np.int64).reshape(-1)
            if c_plot_arr.shape[0] != K:
                c_plot_arr = c_idx
        else:
            c_plot_arr = c_idx

        if args.method == "pca":
            d_in = X.shape[1]
            n_comp = min(2, d_in)
            pca = PCA(n_components=n_comp, random_state=args.seed)
            Z = pca.fit_transform(X)
            ev = float(pca.explained_variance_ratio_.sum())
            x_lab = f"PC1 ({pca.explained_variance_ratio_[0]:.1%})"
            if Z.shape[1] >= 2:
                y_lab = f"PC2 ({pca.explained_variance_ratio_[1]:.1%})"
            else:
                Z = np.concatenate([Z, np.zeros((Z.shape[0], 1), dtype=Z.dtype)], axis=1)
                y_lab = "(D=1，第二维为 0)"
            title_extra = f"PCA 累计方差比={ev:.1%}"
        else:
            perp = args.perplexity
            if perp is None:
                perp = float(min(30, max(2, K - 1)))
            perp = min(perp, float(K - 1) - 1e-6)
            perp = max(1.5, perp)
            if K < 4:
                print(
                    f"[warn] question idx={idx} K={K} 过小，t-SNE 可能不稳定；perplexity={perp}",
                    file=sys.stderr,
                )
            tsne = TSNE(
                n_components=2,
                perplexity=perp,
                max_iter=1000,
                random_state=args.seed,
                init="pca",
            )
            Z = tsne.fit_transform(X)
            x_lab, y_lab = "t-SNE-1", "t-SNE-2"
            title_extra = f"t-SNE perplexity≈{perp:.1f}"

        sc = ax.scatter(
            Z[:, 0],
            Z[:, 1],
            c=c_plot_arr,
            cmap="tab20" if len(np.unique(c_plot_arr)) <= 20 else "hsv",
            s=36,
            alpha=0.85,
            edgecolors="k",
            linewidths=0.3,
        )
        plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        qid = rec.get("question_id", idx)
        ax.set_title(f"qid={qid}  K={K}  {title_extra}\n(color={args.color_by})")
        ax.set_xlabel(x_lab)
        ax.set_ylabel(y_lab)

    # 隐藏多余子图
    for j in range(n, nrows * ncols):
        row, col = divmod(j, ncols)
        axes[row][col].set_visible(False)

    method_name = "PCA" if args.method == "pca" else "t-SNE"
    fig.suptitle(
        f"{method_name} on mean-pooled cluster vectors (first {n} questions)\n{path.name}",
        fontsize=11,
    )
    fig.tight_layout()
    args.out = args.out.resolve()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] 已保存 → {args.out}")


if __name__ == "__main__":
    main()
