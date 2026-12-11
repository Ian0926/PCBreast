"""视觉 token 压缩器：将全部序列的视觉 token 压缩到固定数量。

设计说明：
- 输入为 12 个（或任意 N 个）序列过 Qwen3.5 视觉编码器后拼接的特征
  (S_total, embed_dim)，输出固定 compressed_token_num 个 token（默认 1024）；
- 采用可学习 query + 交叉注意力（Perceiver/Flamingo 风格）：每个 query 自适应
  地关注全部视觉 token（可同时跨越多个序列），输出 token 数恒等于 query 数，
  与输入 token 数无关——因此序列数 N 变化不影响输出形状；
- 输出维度等于 LLM hidden_size（Qwen3.5 视觉输出 hidden=2048=LLM hidden），
  输出直接作为词向量嵌入，无需额外投影层；
- 不注入位置编码：3D 位置信息已由视觉编码器编码进特征内部；
- 级联多层融合（cascaded perceiver，fusion_layers 非空时启用）：query 依次过
  多个交叉注意力块，第 i 级的 KV 为视觉塔第 fusion_layers[i] 层中间特征（先经
  LayerProjector 空间 2×2 合并 + 投影到 embed_dim），最后一级的 KV 为最终层
  pooler 特征；各级参数独立。fusion_layers 为空时退化为单级、仅用 pooler
  特征，与旧结构逐位等价（旧 checkpoint 权重键名不变，可直接加载）。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CrossAttentionBlock(nn.Module):
    """单级 query 交叉注意力块：cross-attention + LayerNorm + FFN。"""

    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=0.0,
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        # FFN：2048 -> 4*2048 -> 2048
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )

    def forward(self, queries: torch.Tensor, key_values: torch.Tensor) -> torch.Tensor:
        """前向：queries 对 key_values 做交叉注意力。

        Args:
            queries: (B, num_queries, embed_dim)。
            key_values: (B, S, embed_dim) 视觉 token 特征。

        Returns:
            (B, num_queries, embed_dim)。
        """
        attn_out, _ = self.cross_attn(queries, key_values, key_values)
        queries = self.norm1(queries + attn_out)
        queries = self.norm2(queries + self.ffn(queries))
        return queries


class LayerProjector(nn.Module):
    """视觉塔中间层特征投影：空间 2×2 合并 + 线性投影到压缩器维度。

    输入为 pre-merger 特征 (S, in_dim)，序列顺序为 (temporal, height, width)、
    width 最快，因此每连续 merge_size² 个 token 恰为一个空间 2×2 组——与塔内
    PatchMerger 的隐式 view 合并语义一致（塔的 merger 只作用于最终层特征，
    中间层需自行合并到相同粒度才能作为级联 KV）。
    """

    def __init__(self, in_dim: int, out_dim: int, merge_size: int = 2) -> None:
        super().__init__()
        self.merge_size = merge_size
        self.proj = nn.Linear(in_dim * merge_size * merge_size, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(…, S, in_dim) → (…, S // merge_size², out_dim)。"""
        m = self.merge_size
        s, c = x.shape[-2:]
        if s % (m * m) != 0:
            raise ValueError(f"token 数 {s} 不是 merge_size²={m * m} 的整数倍")
        x = x.reshape(*x.shape[:-2], s // (m * m), c * m * m)
        return self.proj(x)


class VisionTokenCompressor(nn.Module):
    """视觉 token 压缩器：压缩任意数量视觉 token 到固定 compressed_token_num 个。

    fusion_layers 非空时为级联结构：stage 数 = len(fusion_layers) + 1，
    第 i 级 KV = layer_projectors[i](第 fusion_layers[i] 层特征)，最后一级
    KV = 最终层 pooler 特征；各级 CrossAttentionBlock 参数独立。
    """

    def __init__(
        self,
        embed_dim: int = 2048,
        compressed_token_num: int = 1024,
        num_layers: int = 1,
        num_heads: int = 8,
        fusion_layers: list[int] | None = None,
        vision_hidden_dim: int = 1024,
        spatial_merge_size: int = 2,
    ) -> None:
        """初始化压缩器。

        Args:
            embed_dim: 视觉特征维度（= LLM hidden_size，Qwen3.5 为 2048）。
            compressed_token_num: 压缩后的 token 数（可调参数，即查询数）。
            num_layers: 单级模式的交叉注意力层数（fusion_layers 为空时生效）。
            num_heads: 注意力头数。
            fusion_layers: 视觉塔中间层 hidden_states 索引（浅→深）；空列表 =
                旧单级路径。级数 = len(fusion_layers) + 1，此时 num_layers 被忽略。
            vision_hidden_dim: 视觉塔 pre-merger 特征维度（Qwen3.5 为 1024）。
            spatial_merge_size: 视觉塔空间合并粒度（Qwen3.5 为 2）。
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.compressed_token_num = compressed_token_num
        self.fusion_layers = [int(i) for i in (fusion_layers or [])]
        # 可学习查询向量：数量即压缩目标 token 数
        self.queries = nn.Parameter(torch.randn(compressed_token_num, embed_dim) * 0.02)
        num_stages = len(self.fusion_layers) + 1 if self.fusion_layers else num_layers
        self.blocks = nn.ModuleList(
            [CrossAttentionBlock(embed_dim, num_heads) for _ in range(num_stages)]
        )
        self.layer_projectors = nn.ModuleList(
            [
                LayerProjector(vision_hidden_dim, embed_dim, spatial_merge_size)
                for _ in self.fusion_layers
            ]
        )

    def forward(
        self,
        vision_tokens: torch.Tensor,
        layer_tokens: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """前向：逐级精炼压缩视觉 token。

        Args:
            vision_tokens: (S_total, embed_dim) 或 (B, S_total, embed_dim) 的
                最终层 pooler 特征。
            layer_tokens: fusion_layers 非空时必传；与 fusion_layers 一一对应的
                中间层 pre-merger 特征列表，每个 (S_total * merge²,
                vision_hidden_dim)（或 batched），token 拼接顺序必须与
                vision_tokens 一致。

        Returns:
            (compressed_token_num, embed_dim) 或 (B, compressed_token_num, embed_dim)。
        """
        batched = vision_tokens.dim() == 3
        if not batched:
            vision_tokens = vision_tokens.unsqueeze(0)
        batch_size = vision_tokens.shape[0]
        # 查询向量广播到 batch；级联时浅层特征先注入，最终层 KV 留到最后一级
        queries = self.queries.unsqueeze(0).expand(batch_size, -1, -1)
        stage_kvs: list[torch.Tensor] = []
        if self.fusion_layers:
            if layer_tokens is None or len(layer_tokens) != len(self.fusion_layers):
                raise ValueError(
                    f"layer_tokens 数量 {None if layer_tokens is None else len(layer_tokens)}"
                    f" 与 fusion_layers {self.fusion_layers} 不匹配"
                )
            for proj, lt in zip(self.layer_projectors, layer_tokens):
                if lt.dim() == 2:
                    lt = lt.unsqueeze(0)
                stage_kvs.append(proj(lt))
            stage_kvs.append(vision_tokens)
            for block, kv in zip(self.blocks, stage_kvs):
                queries = block(queries, kv)
        else:
            for block in self.blocks:
                queries = block(queries, vision_tokens)
        if not batched:
            queries = queries.squeeze(0)
        return queries
