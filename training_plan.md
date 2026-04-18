# KV 语义簇分类器：完整训练计划

> 目标：在 LatentMAS 框架中，对 Refiner 的 KV Cache 进行语义聚类，训练一个轻量分类器，
> 在 Judger 推理前自动识别并删除"危险簇"，从而提升最终答案正确率。

---

## 一、整体架构

```
消融实验收集数据
      ↓
原生 KV 向量提取（单层 K，reshape 为 [N, 1024]）
      ↓
MultiQueryAttentionPool → [256]（每个簇的固定表示）
      ↓
跨簇 Transformer Encoder（k 个簇作为序列）
      ↓
每个簇输出 3 分类 logits → {关键簇, 中性簇, 危险簇}
      ↓
推理时删除危险簇对应的 KV 位置，传给 Judger
```

---

## 二、数据集选择与配比

### 2.1 各数据集性能参考

| 数据集 | 原始正确率 | 删簇后正确率 | 提升幅度 | 可救回率（错题中能救回的比例） |
|---|---|---|---|---|
| GSM8K | 80% | 94% | +14pp | 70% |
| GPQA | 25% | 65% | +40pp | 53% |
| MBPP | 66% | 84% | +18pp | 53% |
| MedQA | 58% | 78% | +20pp | 48% |

选择 **GSM8K + GPQA + MBPP**，去掉 MedQA（与 GPQA 推理模式高度重叠，信息增益低）。

### 2.2 收集题目数

| 数据集   | 目标收集量 | 说明                       |
| ----- | ----- | ------------------------ |
| GSM8K | 全量    | 主力数据，错误样本多，标注信号干净        |
| GPQA  | 全量    | 原始只有 448 题，用两个不同聚类种子各跑一次 |
| MBPP  | 全量    | 同上，原始约 374 题             |
| MedQA | 全量    |                          |

### 2.3 训练时的采样权重

GPQA 和 MBPP 数量远少于 GSM8K，用加权采样防止被主导：

```python
source_weights = {"gsm8k": 1.0, "gpqa": 4.0, "mbpp": 3.0}
weights = [source_weights[rec["source"]] for rec in dataset]
sampler = WeightedRandomSampler(weights, num_samples=len(dataset) * 2)
```
**先不管数据采样数，还需要统计**

---

## 三、数据收集与标注

### 3.1 标注规则（三分类）

| baseline_correct | correct_after_removal | label | 含义 |
|---|---|---|---|
| False | True | **2（危险簇）** | 删掉它能救回答案，应该删 |
| True | False | **0（关键簇）** | 删掉它会破坏答案，不能删 |
| 其余 | 其余 | **1（中性簇）** | 删与不删无影响 |

```python
def assign_label(baseline_correct: bool, correct_after_removal: bool) -> int:
    if not baseline_correct and correct_after_removal:
        return 2  # 危险簇
    if baseline_correct and not correct_after_removal:
        return 0  # 关键簇
    return 1      # 中性簇
```

### 3.2 KV 向量提取（Attention Pooling 的输入）

保留完整序列，交给 AttentionPool 自己学习权重。

```python
def extract_cluster_k(past_kv, cluster_token_indices, layer_idx=-1):
    """
    提取某一层某个簇的 K 向量，reshape 为 [N, num_kv_heads * head_dim]。
    
    cluster_token_indices: 0-based 全局 KV 位置列表
    返回: Tensor [N, 1024]，float32，cpu
    """
    k_full = past_kv[layer_idx][0]              # [num_kv_heads, seq_len, head_dim]
    idx = torch.tensor(cluster_token_indices, dtype=torch.long)
    cluster_k = k_full[:, idx, :]               # [num_kv_heads, N, head_dim]
    
    N = cluster_k.shape[1]
    cluster_k = cluster_k.permute(1, 0, 2)      # [N, num_kv_heads, head_dim]
    cluster_k = cluster_k.reshape(N, -1)         # [N, 1024]  (8 * 128)
    return cluster_k.float().cpu()
```

**注意：** 保存的是原始 `[N, 1024]` 张量（N 变长），而不是池化后的固定向量，
池化在模型 forward 时进行，这样可以在训练中端到端更新 AttentionPool 的参数。

### 3.3 存储格式

磁盘上分两个文件类型：

**`.pt` 文件（张量数据，分 shard 存储）：**

```python
# 每道题一条记录
{
    "question_id":      int,
    "source":           str,          # "gsm8k" / "gpqa" / "mbpp"
    "cluster_ks":       List[Tensor], # 长度 k=20，每个 Tensor [N_i, 1024]，N_i 变长
    "labels":           Tensor,       # shape [20]，值域 {0, 1, 2}
    "baseline_correct": bool,
}
```

**`meta.jsonl` 文件（元信息，纯文本可读）：**

```jsonl
{"question_id": 0, "source": "gsm8k", "question": "Janet sells...", "baseline_correct": false,
 "k": 20, "token_timesteps": [[695,697,...], ...], "labels": [1,2,1,...],
 "correct_after_removal": [false,true,false,...],
 "label_counts": {"critical": 0, "neutral": 18, "dangerous": 2}}
```

**磁盘结构：**

```
data/
├── shard_0000.pt    ← 前 500 题
├── shard_0001.pt    ← 500-1000 题
├── ...
└── meta.jsonl       ← 所有题的元信息
```

### 3.4 全中性题目的处理

baseline=True 且所有簇删除后都正确的题目，20 个标签全为 1，梯度信号为零。
收集时如果发现就按照50%的概率保留

---

## 四、模型架构

### 4.1 完整数据流

```
cluster_k [num_kv_heads, N, head_dim]
    ↓ permute + reshape
[N, 1024]           # 保留完整序列，N 个 token 各自独立
    ↓ MultiQueryAttentionPool(input_dim=1024, output_dim=256, num_queries=4)
[256]               # 4 个 query 从不同角度汇总簇的信息
    ↓ 对 k=20 个簇重复上述操作（共享同一个 AttentionPool）
[20, 256]           # 20 个簇的表示序列
    ↓ 跨簇 Transformer Encoder（2层，4头，FFN=512）
[20, 256]           # 簇间互相参考，建立相对关系
    ↓ Linear(256, 3)
[20, 3]             # 每个簇的三分类 logits
```

### 4.2 MultiQueryAttentionPool

```python
class MultiQueryAttentionPool(nn.Module):
    """
    把变长序列 [N, input_dim] 压缩为固定向量 [output_dim]。
    使用 num_queries 个可学习 query，每个 query 关注不同语义维度。
    """
    def __init__(self, input_dim=1024, output_dim=256, num_queries=4):
        super().__init__()
        self.queries    = nn.Parameter(torch.randn(num_queries, output_dim))
        self.key_proj   = nn.Linear(input_dim, output_dim, bias=False)
        self.value_proj = nn.Linear(input_dim, output_dim, bias=False)
        self.out_proj   = nn.Linear(num_queries * output_dim, output_dim)
        self.scale      = output_dim ** -0.5

    def forward(self, x):
        # x: [N, input_dim]
        K = self.key_proj(x)                               # [N, output_dim]
        V = self.value_proj(x)                             # [N, output_dim]
        scores  = self.queries @ K.T * self.scale          # [num_queries, N]
        weights = scores.softmax(dim=-1)                   # [num_queries, N]
        out     = (weights @ V).flatten()                  # [num_queries * output_dim]
        return self.out_proj(out)                          # [output_dim]
```

### 4.3 跨簇 Transformer + 分类头

```python
class KVClusterClassifier(nn.Module):
    def __init__(self, input_dim=1024, embed_dim=256, num_queries=4,
                 n_heads=4, n_layers=2, ffn_dim=512, n_clusters=20, n_classes=3):
        super().__init__()
        self.pool = MultiQueryAttentionPool(input_dim, embed_dim, num_queries)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads,
            dim_feedforward=ffn_dim, dropout=0.1,
            batch_first=True, norm_first=True,  # Pre-LN 更稳定
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.classifier  = nn.Linear(embed_dim, n_classes)

    def forward(self, cluster_ks):
        # cluster_ks: List[Tensor]，长度 k，每个 [N_i, 1024]
        cluster_reprs = torch.stack(
            [self.pool(ck) for ck in cluster_ks], dim=0
        )                                          # [k, embed_dim]
        cluster_reprs = cluster_reprs.unsqueeze(0) # [1, k, embed_dim]（batch=1）
        out = self.transformer(cluster_reprs)      # [1, k, embed_dim]
        logits = self.classifier(out.squeeze(0))   # [k, n_classes]
        return logits
```

**总参数量：约 2.4M**（AttentionPool ~788K + Transformer ~1.57M + 分类头 ~768）。

---

## 五、训练细节

### 5.1 损失函数

```python
# 对 label=0（关键簇）和 label=2（危险簇）加权，因为这两类样本稀少
class_weight = torch.tensor([3.0, 1.0, 3.0])  # [关键, 中性, 危险]
loss_fn = nn.CrossEntropyLoss(weight=class_weight)
```

### 5.2 优化器与学习率

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
# 前 5% steps 做 warmup，之后 cosine 衰减
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=1e-3, total_steps=total_steps, pct_start=0.05
)
```

### 5.3 训练超参数

| 参数 | 值 |
|---|---|
| batch size | 32 题 |
| epochs | 50–100（早停，patience=10） |
| layer_idx | -1（聚类时用的层，默认最后一层） |
| k（簇数） | 20 |
| latent_steps | 80 |

### 5.4 数据集划分

**按题目 ID 划分**，不按簇划分（同一道题的簇之间有信息泄露）：

```
训练集：80%
验证集：10%（用于早停和超参数选择）
测试集：10
