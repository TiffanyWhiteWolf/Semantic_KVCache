"""
说明脚本：每个语义簇的「注意力分数」在完整流程里由 run.py 开启
`--kv_cluster_ablation --kv_cluster_attn_score` 计算并随正确率一并打印。

定义（与 kv_cluster_attention / latent_mas 主流程一致）：
- 使用对应 agent（Refiner/Critic）在 `generate_latent_batch` 最后一格 latent 步前向里的 `output_attentions`；
- 取该前向中最后一格 query（latent 步通常 Lq=1）对所有 key 位置的注意力；
- 对属于某簇的 token 位置（前缀中的全局列索引），先在 head 维平均，再对簇内 token 取 mean / max；
- 再对所有 transformer 层分别做上述统计，最后对层取算术平均，得到 k_attn_mean / k_attn_max。

若要在自定义代码里复用，请 import：
  from kv_cluster_attention import attention_stats_for_cluster
  （Judger 前缀单独前向时仍可用 capture_prefix_attentions。）
"""
from __future__ import annotations

from kv_cluster_attention import attention_stats_for_cluster, capture_prefix_attentions

__all__ = ["capture_prefix_attentions", "attention_stats_for_cluster", "main"]


def main() -> None:
    print(
        "请使用主入口运行消融并打印注意力分数，例如：\n"
        "  python run.py --method latent_mas ... "
        "--kv_cluster_ablation --kv_cluster_attn_score ...\n"
        "（与 --kv_cluster_cosine_sim 互斥）\n"
        "实现模块：kv_cluster_attention.py"
    )


if __name__ == "__main__":
    main()
