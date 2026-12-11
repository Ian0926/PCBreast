"""BI-RADS GRPO 奖励函数：类别 0/1 奖励与三维度 rubric 对齐奖励（拆分两个独立 ORM）。

按 5 级合并方案（4A/4B/4C 已并入 4），只识别类别 1/2/3/4/5。
解析规则与 `scripts/py/eval_accuracy.py` 保持一致（代码为源）：
匹配答案句 `The patient's BI-RADS category is <category>` 与
`Final BI-RADS: <category>`，取最后一条匹配；用单词边界避免把
"4A" 之类子串误判为 "4"。无法解析视为错误（奖励 0）。

拆分设计（Qwen3.5-2B_grpo.sh 默认同时启用两个 reward，经 `--reward_weights` 组合，默认 1.0 3.0）：
  - `birads_accuracy`：仅 0/1 类别奖励（硬约束，权重 1.0）
  - `birads_rubric`：仅三维度（形态学/动力学/信号）rubric 对齐奖励，
    归一化到 [0,1]（各维 0-3 分，总分 /9），权重 3.0。
  - `birads_accuracy_rubric`：旧的合并版（acc + rubric 焊死），保留对照。

通过 `--external_plugins code_model_training/birads_plugin/plugin.py` 加载，
plugin.py 会导入本模块并把各 reward 注册进 swift.rewards.orms，
从而 `--reward_funcs birads_accuracy birads_rubric` 可被 CLI 识别。
"""

from __future__ import annotations

import re
from typing import List

from swift.rewards import ORM, orms

VALID_CATEGORIES = {"1", "2", "3", "4", "5"}

# 答案句模式（与 eval_accuracy.py 同源，这里只保留 1-5 五类）
ANSWER_RE = re.compile(
    r"(?:the patient's bi-rads category is|bi-rads category is|final bi-rads:)"
    r"\s*\b([1-5])\b",
    re.IGNORECASE,
)


def parse_category(response: str) -> str | None:
    """从模型响应中解析 BI-RADS 类别；取最后一条匹配，解析失败返回 None。"""
    matches = ANSWER_RE.findall(response or "")
    if not matches:
        return None
    cat = matches[-1].upper()
    return cat if cat in VALID_CATEGORIES else None


class BiRADSAccuracy(ORM):
    """结果奖励：预测类别与 GT `birads` 一致得 1.0，否则 0.0。"""

    def __call__(self, completions: List[str], birads: List[str] | None = None, **kwargs) -> List[float]:
        """对每个 completion 计算 0/1 奖励。

        Args:
            completions: 模型生成回复列表（与 `birads` 逐条对齐）。
            birads: 数据集 `birads` 字段（GT 类别，字符串列表）。

        Returns:
            与 completions 等长的 0/1 奖励列表。
        """
        gts = list(birads or [])
        rewards = []
        for i, completion in enumerate(completions):
            gt = str(gts[i]).strip().upper() if i < len(gts) else None
            pred = parse_category(completion)
            rewards.append(1.0 if pred is not None and gt is not None and pred == gt else 0.0)
        return rewards


class BiRADSAcuracyRubric(ORM):
    """类别 0/1 + 三维度 rubric 对齐奖励（API judge，模型由 JUDGE_MODEL 指定）。

    通过 JUDGE_API_KEY、JUDGE_BASE_URL 和 JUDGE_MODEL 配置 API（见 .env.example）。

    reward = 1.0·[类别正确] + 0.5·(morphology/3) + 0.5·(kinetics/3) + 0.5·(signal/3)

    参照为数据集 `gt_cot` 列（数据准备阶段从 assistant 剥离好的 thinking 正文）：
    - 模型生成 completion 的 thinking 正文与之做三维度对齐度打分（0-3/维）
    - judge 失败/空输入 → rubric 分量记 0（不打断训练）
    并发/缓存见 `judge_client.AlignmentJudge`。
    """

    def __init__(self, *args, **kwargs) -> None:
        # swift 实例化 ORM 时会传 trainer args（reward_func_class(args=args)），这里吞掉
        from birads_plugin.judge_client import AlignmentJudge

        self._judge = AlignmentJudge()

    def __call__(
        self,
        completions: List[str],
        birads: List[str] | None = None,
        gt_cot: List[str] | None = None,
        **kwargs,
    ) -> List[float]:
        refs = [str(x) if x is not None else "" for x in (gt_cot or [])]
        rubric = self._judge.align_batch(completions, refs)
        gts = list(birads or [])
        rewards = []
        for i, completion in enumerate(completions):
            gt = str(gts[i]).strip().upper() if i < len(gts) else None
            pred = parse_category(completion)
            acc = 1.0 if pred is not None and gt is not None and pred == gt else 0.0
            rub = 0.0
            r = rubric[i]
            if r is not None:
                rub = 0.5 * (r["morphology"] + r["kinetics"] + r["signal"]) / 3.0
            rewards.append(acc + rub)
        return rewards


class BiRADSRubric(ORM):
    """三维度 rubric 对齐奖励（API judge，模型由 JUDGE_MODEL 指定）。

    reward = (morphology + kinetics + signal) / 9    # 各维 0-3 分，总分 0-9 归一化到 [0,1]

    -- 与 `BiRADSAccuracy`（0/1 类别）拆分为两个独立 ORM，由 GRPO `--reward_weights`
    组合（脚本默认 1.0 3.0：类别硬约束保底 + rubric 对齐度主导），避免合并版
    焊死 acc 导致 rubric 分反客为主 --
    参照为数据集 `gt_cot` 列（数据准备阶段从 assistant 剥离好的 thinking 正文）：
    - 模型生成 completion 的 thinking 正文与之做三维度对齐度打分（0-3/维）
    - judge 失败/空输入 → 记 0（不打断训练）
    并发/缓存见 `judge_client.AlignmentJudge`。
    """

    def __init__(self, *args, **kwargs) -> None:
        # swift 实例化 ORM 时会传 trainer args（reward_func_class(args=args)），这里吞掉
        from birads_plugin.judge_client import AlignmentJudge

        self._judge = AlignmentJudge()

    def __call__(
        self,
        completions: List[str],
        gt_cot: List[str] | None = None,
        **kwargs,
    ) -> List[float]:
        refs = [str(x) if x is not None else "" for x in (gt_cot or [])]
        rubric = self._judge.align_batch(completions, refs)
        rewards = []
        for r in rubric:
            if r is None:
                rewards.append(0.0)
            else:
                rewards.append((r["morphology"] + r["kinetics"] + r["signal"]) / 9.0)
        return rewards


class BiRADSOrdinal(ORM):
    """类别序距离奖励：R = 1 - |pred-gt|/4（BI-RADS 1-5 序数，天然渐进）。

    相对 0/1：对"接近正确"的类给部分奖励，避免边界样本"一错全 0"，
    从而稀释"拿不准就押 4"的动机；对"全错但类不同"也给连续 reward，
    消除组内零方差死区。可选对 pred=4 且 gt!=4 额外扣分以进一步压 4 偏置。
    """

    def __init__(self, *args, **kwargs) -> None:
        # swift 实例化 ORM 时会传 trainer args（reward_func_class(args=args)），这里吞掉
        pass

    def __call__(
        self,
        completions: List[str],
        birads: List[str] | None = None,
        **kwargs,
    ) -> List[float]:
        """对每个 completion 计算类别序距离奖励。

        reward = 1 - |pred - gt| / 4；可选对 pred=='4' 且 gt!='4' 额外 -0.1 压 4 偏置。
        无法解析/缺 GT → 记 0。
        """
        gts = list(birads or [])
        rewards = []
        for i, completion in enumerate(completions):
            gt = str(gts[i]).strip().upper() if i < len(gts) else None
            pred = parse_category(completion)
            if pred is None or gt is None or gt not in VALID_CATEGORIES:
                rewards.append(0.0)
                continue
            r = 1.0 - abs(int(pred) - int(gt)) / 4.0
            if pred == "4" and gt != "4":
                r -= 0.1
            rewards.append(max(r, 0.0))
        return rewards


class BiRADSConfusion(ORM):
    """B1-混淆感知奖励：对抗"押 4 塌缩"。

    正确：按 GT 类给 base——4 是模型最偏爱的保守中间类，正确预测 4 的边际信息量更低，故降权：
      base = {1:1.0, 2:1.0, 3:1.0, 4:0.6, 5:1.0}
    错误：给负分，且"错判为 4"额外重罚：
      r = -0.3 * |pred-gt| / 4        # 基础按类别距离，越错越重
      if pred=='4' and gt!='4': r -= 0.5   # 押 4 重罚

    设计要点：GRPO advantage 做组内归一化（同 prompt 的 G 路采样减均值除方差），
    会抵消"正确奖励"的绝对权重（同 GT 组内为常数），因此真正改变"别押 4"的是
    **错误句的相对排序**——让"错判为 4"远糟过其它错误。负分同时提供组内梯度，
    避免整组同值（零方差）死区。
    """

    BASE = {"1": 1.0, "2": 1.0, "3": 1.0, "4": 0.6, "5": 1.0}

    def __init__(self, *args, **kwargs) -> None:
        # swift 实例化 ORM 时会传 trainer args（reward_func_class(args=args)），这里吞掉
        pass

    def __call__(
        self,
        completions: List[str],
        birads: List[str] | None = None,
        **kwargs,
    ) -> List[float]:
        """对每个 completion 计算混淆感知奖励。无法解析/缺 GT → 记 0。"""
        gts = list(birads or [])
        rewards = []
        for i, completion in enumerate(completions):
            gt = str(gts[i]).strip().upper() if i < len(gts) else None
            pred = parse_category(completion)
            if pred is None or gt is None or gt not in VALID_CATEGORIES:
                rewards.append(0.0)
                continue
            if pred == gt:
                rewards.append(self.BASE[gt])
                continue
            r = -0.3 * abs(int(pred) - int(gt)) / 4.0
            if pred == "4":
                r -= 0.5
            rewards.append(r)
        return rewards


orms["birads_accuracy"] = BiRADSAccuracy
orms["birads_accuracy_rubric"] = BiRADSAcuracyRubric
orms["birads_rubric"] = BiRADSRubric
orms["birads_ordinal"] = BiRADSOrdinal
orms["birads_confusion"] = BiRADSConfusion
