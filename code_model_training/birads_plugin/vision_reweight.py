"""视觉敏感 Token 重加权 GRPO（方案 v2）：Δlogp 驱动的逐 token 损失重加权。

原理（方案 v2）：
  对 rollout 轨迹的每个 response token 计算双条件对数概率差
      Δ_i = logp_A(t_i | prompt+MRI) − logp_B(t_i | prompt-only)
  A 路复用训练 forward 已算的 old_per_token_logps；B 路在同一 no_grad 块内
  对**去掉视觉输入**的同一 batch 再做一次 forward（wrapper 在 birads_volumes
  缺省时自动退化为纯文本路径，占位 token 退化为自身词向量，位置严格对齐）。
  全部正 Δ（证据型）token 中 |Δ| top-K（K=0.2）进入视觉敏感集 S（Δ≤0 恒为权重 1），
  权重 w_i = min(1 + γ·Δ_i, w_max)（γ=1.0，温和版强度），
  归一化 = **有效位均值 1**（w̃ = w·n_valid/Σw；2026-09-16 修复 Σ=1 归一在 token-mean
  聚合下 PG 被隐含除以 ~ltk≈900、KL 相对放大 ~900 倍的缺陷），
  归一后乘在 GRPO 的 per-token
  PG 项上（KL 相加之前，KL 不加权）。
轨迹级机制（reward / 组内 advantage / clip / KL / 轨迹间聚合）全部不动：
w̃ 有效位均值 = 1 保证行损失尺度与标准 GRPO 一致，仅重分配轨迹内梯度。
warmup 期 w≡mask → w̃≡1，精确退化为标准 GRPO。

实现方式（不修改 swift 源码，随 plugin 导入即生效，类级 monkey-patch 幂等）：
  Patch 1：包装 GRPOTrainer._prepare_batch_inputs —— 原调用返回后逐 grpo_batch
           计算 B 路 logp 并挂 vision_weights 属性
  Patch 2：源码级注入 GRPOTrainer._compute_loss_and_metrics —— 在
           `if entropy_mask is not None:` 锚点前插入逐 token 乘法
           （该锚点位于 per_token_kl 相加之前，见 grpo_trainer.py:878-882）

配置（环境变量，grpo.sh 传参）：
  BIRADS_VW_ENABLE       1 开启 / 0 关闭（默认 0，即标准 GRPO 基线）
  BIRADS_VW_K            S 集 top-k%（默认 0.2）
  BIRADS_VW_GAMMA        Δ>0（证据型）斜率（默认 1.0）
  BIRADS_VW_MAX          权重上限（默认 2.5）
  BIRADS_VW_WARMUP       前 N 步等效关闭（默认 0，即不 warmup）
  BIRADS_VW_LOG_EVERY    日志间隔步数（默认 50）
注意：use_liger_loss 分支绕过 _compute_loss_and_metrics，本方案不兼容 liger
（本项目未启用 liger）。
"""
from __future__ import annotations

import inspect
import logging
import os
import sys
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)

_VISION_KEYS = ("birads_volumes", "birads_grid_thw", "birads_num_volumes")
_ANCHOR = "if entropy_mask is not None:"


@dataclass
class VisionReweightConfig:
    enable: bool = False
    k: float = 0.2
    gamma: float = 1.0
    w_max: float = 2.5
    warmup_steps: int = 0
    log_every: int = 50

    @classmethod
    def from_env(cls) -> "VisionReweightConfig":
        env = os.environ.get
        return cls(
            enable=env("BIRADS_VW_ENABLE", "0") == "1",
            k=float(env("BIRADS_VW_K", "0.2")),
            gamma=float(env("BIRADS_VW_GAMMA", "1.0")),
            w_max=float(env("BIRADS_VW_MAX", "2.5")),
            warmup_steps=int(env("BIRADS_VW_WARMUP", "0")),
            log_every=int(env("BIRADS_VW_LOG_EVERY", "50")),
        )


def make_weights(delta: torch.Tensor, completion_mask: torch.Tensor,
                 cfg: VisionReweightConfig,
                 global_step: int) -> tuple[torch.Tensor, torch.Tensor]:
    """按方案 v2（P2 修正 + 温和版强度）计算逐 token 权重。

    delta: [B, T] 带符号 Δ（A 路 old_per_token_logps − B 路 logp）
    completion_mask: [B, T]，1 = response token
    S = 正 Δ（证据型）内 |Δ| top-K（K=BIRADS_VW_K，默认 0.2）；Δ≤0 恒为权重 1。
    w_i = min(1 + γ·Δ_i, w_max)（i∈S，γ=BIRADS_VW_GAMMA 默认 1.0）。

    归一化（2026-09-16 修复）：
      w̃ = w · n_valid / Σ_valid(w)   ⇒   **有效位均值 = 1**
    旧版 `w/Σw`（Σ=1）在 swift 的 token-mean 聚合下会把 PG 项隐含除以
    Σw ≈ ltk ≈ 900（非有效位 w=1 也计入分母），且 KL 在锚点后相加不被缩放，
    等效 KL 系数放大 ~ltk 倍 → 策略被拴死在参考模型（loss 85% 来自 β·KL）。
    修复后 w≡1 时 w̃≡1，精确退化标准 GRPO；padding 位 w̃=0。

    返回 (w̃ [B,T], in_S [B,T])。warmup 期 w≡mask → w̃≡1（标准 GRPO）。
    """
    mask = completion_mask.bool()
    pos_mask = (delta > 0) & mask
    n_pos = pos_mask.sum(1)                                             # [B]
    kth = (n_pos.float() * cfg.k).long().clamp(min=1)                   # [B]
    d_pos = delta.abs() * pos_mask
    thresh = d_pos.sort(dim=1, descending=True).values.gather(
        1, (kth - 1).unsqueeze(1))                                      # [B,1] 正 Δ 中第 kth 大
    in_S = (delta.abs() >= thresh) & pos_mask
    w = torch.ones_like(delta)
    w[in_S] = torch.clamp(1 + cfg.gamma * delta[in_S], max=cfg.w_max)
    w = w * mask                                                        # 非有效位置置 0（分母只含有效位）
    if global_step < cfg.warmup_steps:
        w = mask.to(w.dtype)                                            # warmup：有效位全 1
    w_tilde = w * mask.sum(dim=1, keepdim=True) / w.sum(dim=1, keepdim=True).clamp(min=1e-8)
    return w_tilde, in_S


def _attach_vision_weights(trainer, batches: list, cfg: VisionReweightConfig) -> None:
    """原 _prepare_batch_inputs 返回后：逐 grpo_batch 计算 B 路 logp 并挂 vision_weights。

    仅在训练模式执行：训练内 eval 保持标准 GRPO 口径（不加权、不花 B 路算力）。
    约束：text 前向恒走 single 路径（birads 模板 padding_free=False 且
    per_device_bs == expected_bs 时 batch_size > expected_bs 不成立）；
    若未来配置触发 chunked 路径，origin_data=None 会失败并被上层 try 兜底。
    """
    if not trainer.model.training:
        return
    from swift.trainers import disable_gradient_checkpointing

    step = trainer.state.global_step if getattr(trainer, "state", None) is not None else 0
    sum_abs_d = sum_pos = sum_s_frac = n = 0.0
    for item in batches:
        gb = item["grpo_batch"]
        if gb.old_per_token_logps is None:
            continue
        mi_text = {k: v for k, v in item["model_inputs"].items() if k not in _VISION_KEYS}
        with torch.no_grad(), disable_gradient_checkpointing(
                trainer.model, trainer.args.gradient_checkpointing_kwargs):
            logp_b, _ = trainer._get_per_token_logps_and_entropies(
                trainer.model, mi_text, gb, compute_entropy=False, origin_data=None)
        delta = gb.old_per_token_logps - logp_b
        w_tilde, in_S = make_weights(delta, gb.completion_mask, cfg, step)
        gb.vision_weights = w_tilde
        valid = gb.completion_mask.bool()
        sum_abs_d += float(delta.abs()[valid].mean())
        sum_pos += float((delta[valid] > 0).float().mean())
        sum_s_frac += float(in_S[valid].float().mean())
        n += 1
    if n == 0:
        return
    mode = "train" if trainer.model.training else "eval"
    metrics = trainer._metrics.get(mode)
    if metrics is not None:
        metrics.setdefault("vision/delta_abs_mean", []).append(sum_abs_d / n)
        metrics.setdefault("vision/frac_positive", []).append(sum_pos / n)
        metrics.setdefault("vision/s_coverage", []).append(sum_s_frac / n)
    if step > 0 and step % max(cfg.log_every, 1) == 0:
        logger.info(
            "[vision-reweight] step=%s mean|Δ|=%.4f frac_pos=%.3f s_cover=%.3f "
            "(γ=%.2f k=%.2f w_max=%.2f)",
            step, sum_abs_d / n, sum_pos / n, sum_s_frac / n,
            cfg.gamma, cfg.k, cfg.w_max)


_ANCHOR_INJECT = (
    # 注意：注入发生在 textwrap.dedent 之后的源码上，锚点位于方法体顶层（4 空格层）
    "vision_w = getattr(grpo_batch, 'vision_weights', None)\n"
    "    if vision_w is not None:\n"
    "        per_token_loss = per_token_loss * vision_w\n"
    "    " + _ANCHOR
)


def install() -> None:
    """类级 monkey-patch（幂等）。cfg.enable=0 时包装透传，零额外计算。"""
    from swift.rlhf_trainers.grpo_trainer import GRPOTrainer

    if getattr(GRPOTrainer, "_vision_reweight_installed", False):
        return
    GRPOTrainer._vision_reweight_installed = True
    cfg = VisionReweightConfig.from_env()

    orig_prepare = GRPOTrainer._prepare_batch_inputs

    def prepare_with_vision(self, samples):
        batches = orig_prepare(self, samples)
        if cfg.enable:
            try:
                _attach_vision_weights(self, batches, cfg)
            except Exception:  # 打分失败不终止训练：本轮 vision_weights 置 None（=标准 GRPO）
                logger.exception("[vision-reweight] B 路打分失败，本轮跳过重加权")
                for item in batches:
                    item["grpo_batch"].vision_weights = None
        return batches

    GRPOTrainer._prepare_batch_inputs = prepare_with_vision

    if cfg.enable:
        # 源码级注入（P6：锚点位于 per_token_kl 相加之前，仅重加权 PG 项）
        import textwrap
        src = textwrap.dedent(inspect.getsource(GRPOTrainer._compute_loss_and_metrics))
        if _ANCHOR not in src:
            raise RuntimeError(
                "[vision-reweight] 未找到 loss 注入锚点 `if entropy_mask is not None:`，"
                "swift grpo_trainer 版本可能已变更，请人工核对注入位置")
        new_src = src.replace(_ANCHOR, _ANCHOR_INJECT, 1)
        filename = GRPOTrainer._compute_loss_and_metrics.__code__.co_filename
        module_ns = dict(sys.modules[GRPOTrainer.__module__].__dict__)
        exec(compile(new_src, filename=f"<vision_reweight:{filename}>", mode="exec"),
             module_ns)
        GRPOTrainer._compute_loss_and_metrics = module_ns["_compute_loss_and_metrics"]
        logger.info(
            "[vision-reweight] 已启用：γ=%.2f k=%.2f w_max=%.2f warmup=%d"
            "（S = 正 Δ 内 top-K 的证据型 token；有效位均值=1 归一）",
            cfg.gamma, cfg.k, cfg.w_max, cfg.warmup_steps)
    else:
        logger.info("[vision-reweight] 未启用（BIRADS_VW_ENABLE=0），仅挂载透传包装")


# 模块导入即安装补丁（plugin.py 仅 import 本模块；不调用 install() 补丁不会生效）
install()
