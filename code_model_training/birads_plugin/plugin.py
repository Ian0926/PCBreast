"""SWIFT 插件入口：注册 BI-RADS Qwen3.5 模型类型与模板。

通过 `--external_plugins code_model_training/birads_plugin/plugin.py` 加载，
不修改 swift 源码。注册内容：
- MLLMModelType.birads_qwen3_5 -> BiRADSQwen3_5Loader（挂载压缩器 + 占位 token）
- MLLMTemplateType.birads_qwen3_5 -> BiRADSQwen3_5Template（NIfTI 编码 + 视觉注入）
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# swift 的 import_external_file 会把插件作为顶层模块导入（仅把插件目录加入
# sys.path），因此这里显式把插件包根目录也加入 sys.path，并使用绝对导入。
_PLUGIN_DIR = Path(__file__).resolve().parent
_PACKAGE_DIR = _PLUGIN_DIR.parent
for _p in (str(_PLUGIN_DIR), str(_PACKAGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from swift.model import Model, ModelGroup, ModelMeta, register_model
from swift.model.constant import MLLMModelType
from swift.model.model_arch import ModelArch
from swift.template import register_template
from swift.template.constant import MLLMTemplateType
from swift.template.templates.qwen import QwenTemplateMeta

from birads_plugin.config import load_config, validate_config
from birads_plugin.model_loader import BiRADSQwen3_5Loader
from birads_plugin.template_birads import BiRADSQwen3_5Template

# 导入即注册 GRPO 奖励函数 birads_accuracy 到 swift.rewards.orms
import birads_plugin.reward  # noqa: F401

# 导入即安装 GRPO 视觉敏感 token 重加权补丁（BIRADS_VW_ENABLE=0 时为透传，零开销）
import birads_plugin.vision_reweight  # noqa: F401

logger = logging.getLogger(__name__)

# 推理时强制 Qwen3.5 GatedDeltaNet 解码走 transformers 内置 torch fallback，
# 绕开 FLA Triton / causal-conv1d 原生 kernel 在部分 GPU 上的越界写崩溃
# （仅 env 显式开启时生效，训练不受影响）
if os.environ.get("BIRADS_FORCE_TORCH_GDN") == "1":
    import transformers.models.qwen3_5.modeling_qwen3_5 as qwen35_modeling

    qwen35_modeling.causal_conv1d_update = None
    qwen35_modeling.fused_recurrent_gated_delta_rule = None
    qwen35_modeling.FusedRMSNormGated = None
    logger.info("BIRADS_FORCE_TORCH_GDN=1: GatedDeltaNet decode forced to torch fallback")


def _register() -> None:
    """注册自定义模型类型与模板（幂等，可重复导入）。"""
    if getattr(_register, "_done", False):
        return
    cfg = load_config()
    validate_config(cfg)

    # MLLMModelType/MLLMTemplateType 是普通常量类，可直接扩展字符串成员
    MLLMModelType.birads_qwen3_5 = "birads_qwen3_5"
    MLLMTemplateType.birads_qwen3_5 = "birads_qwen3_5"

    register_model(
        ModelMeta(
            MLLMModelType.birads_qwen3_5,
            [
                ModelGroup(
                    [Model(model_path=None)],
                    template=MLLMTemplateType.birads_qwen3_5,
                )
            ],
            loader=BiRADSQwen3_5Loader,
            model_arch=ModelArch.qwen2_vl,
            architectures=["Qwen3_5ForConditionalGeneration"],
            requires=["transformers>=5.0.0.dev", "qwen_vl_utils>=0.0.14"],
        )
    )
    register_template(
        QwenTemplateMeta(
            MLLMTemplateType.birads_qwen3_5,
            template_cls=BiRADSQwen3_5Template,
            default_system=None,
            thinking_prefix="<think>\n",
            non_thinking_prefix="<think>\n\n</think>\n\n",
            agent_template="qwen3_5",
            is_thinking=True,
        )
    )
    logger.info("BI-RADS 插件注册完成: model_type=%s template=%s", MLLMModelType.birads_qwen3_5,
                MLLMTemplateType.birads_qwen3_5)
    _register._done = True


_register()


def _patch_grpo_nifti() -> None:
    """monkey-patch OnPolicySample.to_template_dict，让 GRPO rollout encode 能拿到 nifti。

    背景：swift GRPO 用 `to_template_dict()` 重构 encode 入参时，会把 dataset passthrough
    列（nifti 在此）丢弃，只保留 chat_template_kwargs（见 swift/rl_core/data.py 注释
    "other extra columns are reward-only and excluded from encode"），导致模板 `_encode`
    从 extra_kwargs 取不到 nifti 而报「记录缺少 nifti 字段」。SFT 直接对 raw record 调
    encode（record 整体作 extra_kwargs）所以不受影响。

    这里包装该方法，把 extra 中多模态必需字段（nifti）并入返回 dict；`StdTemplateInputs.from_dict`
    会把非字段名的键放入 extra_kwargs，从而 `_encode` 的 `inputs.extra_kwargs["nifti"]` 可取到。
    幂等；SFT 环境无 rl_core 时静默跳过。
    """
    try:
        from swift.rl_core.data import OnPolicySample
    except Exception:  # 无 RL 组件的环境（仅 SFT）则跳过
        logger.warning("跳过 GRPO nifti 补丁：无法导入 swift.rl_core.data（可能仅 SFT 环境）")
        return

    # --- 读取 extra 里的 nifti（兼容直接存放与 _extra_kwargs 嵌套两种） ---
    def _nifti_of(sample) -> object:
        extra = getattr(sample, "extra", None) or {}
        nested = extra.get("_extra_kwargs") or {}
        return extra.get("nifti") or nested.get("nifti")

    # --- patch 1: to_infer_request（GRPO rollout 主路径）---
    # include_extra=False（默认）时 swift 不转发 dataset passthrough 列（nifti），
    # 导致 InferRequest 进不了 encode。这里把 nifti 塞进 `objects`（InferRequest
    # 正式字段，经 asdict/template 能传入 encode）。
    orig_infer = OnPolicySample.to_infer_request
    if not getattr(orig_infer, "_birads_patched", False):
        def _infer_patched(self, include_extra: bool = False):
            req = orig_infer(self, include_extra=include_extra)
            nifti = _nifti_of(self)
            if nifti is not None:
                objects = dict(getattr(req, "objects", None) or {})
                objects["nifti"] = nifti
                req.objects = objects
            return req
        _infer_patched._birads_patched = True
        OnPolicySample.to_infer_request = _infer_patched
        logger.info("GRPO to_infer_request 已打补丁：nifti 写入 InferRequest.objects")

    # --- patch 2: to_template_dict（GRPO 后处理 encode 路径，grpo_trainer.py:1814）---
    orig = OnPolicySample.to_template_dict
    if not getattr(orig, "_birads_patched", False):
        def _dict_patched(self):
            d = orig(self)
            nifti = _nifti_of(self)
            if nifti is not None:
                d["nifti"] = nifti
            return d
        _dict_patched._birads_patched = True
        OnPolicySample.to_template_dict = _dict_patched
        logger.info("GRPO to_template_dict 已打补丁：nifti 并入 encode 入参")


_patch_grpo_nifti()
