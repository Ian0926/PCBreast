"""BI-RADS Qwen3.5 对话模板：NIfTI 多序列体积的编码与视觉特征注入。

继承 Qwen3_5Template，覆写三个钩子（train/infer 共用同一套逻辑）：
1. `_encode`：在 dataloader worker 中执行——tokenize 文本、把 user 内容中的
   `<nii_placeholder>` 标记展开为 compressed_token_num 个占位 token，并预处理
   全部 NIfTI 序列为体积张量 `birads_volumes`；
2. `_data_collator_mm_data`：batch 内合并体积（序列维按最大 N 零填充，
   附带每行有效序列数 birads_num_volumes）；
3. `_post_encode`：空实现——视觉计算已注入模型 forward（见 model_loader 的
   forward 包装），模型收到 input_ids 与 birads_volumes 后内部完成
   "逐体积过视觉编码器 -> 压缩 -> masked_scatter 替换占位词向量"，
   与原生 pixel_values 流程同构，训练有梯度、generate 可续步。

不传 image/video_grid_thw：Qwen3.5 的 compute_3d_position_ids 在无多模态
网格时走纯文本位置（已验证源码逻辑），因此无需处理 mrope 特殊位置。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

import torch
from swift.template.template_inputs import StdTemplateInputs
from swift.template.templates.qwen import Qwen3_5Template
from swift.template.utils import findall

from birads_plugin.config import load_config
from birads_plugin.nifti_loader import preprocess_record

logger = logging.getLogger(__name__)


class BiRADSQwen3_5Template(Qwen3_5Template):
    """BI-RADS Qwen3.5 模板：处理 NIfTI 多序列输入并注入压缩后的视觉 token。"""

    def init_processor(self, processor) -> None:
        """初始化处理器后解析占位 token id 与压缩配置。"""
        super().init_processor(processor)
        # 优先读取模型目录下的存档配置（续训/推理一致性）
        model_dir = getattr(getattr(processor, "model_info", None), "model_dir", None)
        self.birads_cfg = load_config(model_dir)
        token = self.birads_cfg["nii_placeholder_token"]
        tokenizer = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor
        token_id = tokenizer.convert_tokens_to_ids(token)
        assert token_id != tokenizer.unk_token_id, (
            f"占位 token `{token}` 未加入 tokenizer，请确认插件加载成功（new_special_tokens）"
        )
        self.nii_token_id = token_id
        self.compressed_token_num = int(self.birads_cfg["compressed_token_num"])

    def _encode(self, inputs: StdTemplateInputs) -> Dict[str, Any]:
        """编码一条记录：文本 tokenize + 占位 token 展开 + NIfTI 体积预处理。"""
        encoded = super()._encode(inputs)
        # nifti 来源：SFT 走 extra_kwargs 顶层；GRPO rollout 经 `to_infer_request`
        # 把 nifti 塞进 `objects`（plugin.py 已 patch），这里兜底取两者。
        nifti_paths = inputs.extra_kwargs.get("nifti") or (inputs.objects or {}).get("nifti")
        if not nifti_paths:
            # 纯文本/日志 encode（如 _log_rollout 记录 prompt）：无 NIfTI 需求，
            # 不展开占位、不预处理体积，直接返回父类纯文本结果。训练/rollout
            # encode 均带 nifti，走下方完整路径。
            logger.info("_encode: 无 nifti，按纯文本 encode 处理（日志/纯文本场景）")
            return encoded

        input_ids = encoded["input_ids"]
        labels = encoded["labels"]
        loss_scale = encoded.get("loss_scale")
        mm_mask = [False] * len(input_ids)
        token_id = self.nii_token_id
        idx_list = findall(input_ids, token_id)
        if not idx_list:
            raise ValueError(
                f"user 内容缺少 `{self.birads_cfg['nii_placeholder_token']}` 标记，"
                "请在 JSONL 记录的用户消息开头添加该标记"
            )

        num_tokens = self.compressed_token_num

        def _get_new_tokens(i: int) -> List[int]:
            # 每个占位标记展开为固定数量的占位 token（label 置 -100，不参与 loss）
            return [token_id] * num_tokens

        input_ids, labels, loss_scale, mm_mask = self._extend_tokens(
            input_ids, labels, loss_scale, idx_list, _get_new_tokens, mm_mask=mm_mask)

        encoded["input_ids"] = input_ids
        encoded["labels"] = labels
        encoded["loss_scale"] = loss_scale

        # NIfTI 预处理（序列数 N 动态，缺失序列直接跳过）
        volumes, grid_thw = preprocess_record(nifti_paths, self.birads_cfg)
        encoded["birads_volumes"] = volumes
        encoded["birads_grid_thw"] = grid_thw
        return encoded

    def _data_collator_mm_data(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """batch 合并体积数据：组维零填充 + 有效组数 + 网格拼接。"""
        res = super()._data_collator_mm_data(batch)
        groups = [b["birads_volumes"] for b in batch if b.get("birads_volumes") is not None]
        if not groups:
            return res
        max_g = max(v.shape[0] for v in groups)  # 最大总组数
        padded = []
        for v in groups:
            if v.shape[0] < max_g:
                # 组维补零（前向时只处理有效组）
                pad = torch.zeros((max_g - v.shape[0],) + v.shape[1:], dtype=v.dtype)
                v = torch.cat([v, pad], dim=0)
            padded.append(v)
        res["birads_volumes"] = torch.stack(padded)  # (B, maxG, 3, H, W)
        res["birads_num_volumes"] = torch.tensor([v.shape[0] for v in groups])  # (B,) 每组总组数
        grids = [b["birads_grid_thw"] for b in batch if b.get("birads_grid_thw") is not None]
        res["birads_grid_thw"] = torch.concat(grids, dim=0)  # (total_G, 3)
        return res

    def prepare_generate_kwargs(self, generate_kwargs: Dict[str, Any], *, model=None) -> Dict[str, Any]:
        """生成前清理：剔除数据集元数据键（防止泄漏进 generate 的 model_kwargs 校验）。"""
        # 数据集记录的元字段（nifti/hospital/findings/impression/birads 等）在部分
        # 调用链中会混入 generate kwargs，这里防御性剔除
        metadata_keys = {"nifti", "hospital", "findings", "impression", "birads", "_extra_kwargs"}
        for key in metadata_keys:
            generate_kwargs.pop(key, None)
        return super().prepare_generate_kwargs(generate_kwargs, model=model)

    def _post_encode(self, model, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """空实现：视觉计算已注入模型 forward（见 model_loader 的 forward 包装）。

        模型 forward 收到 input_ids（含占位 token）与 birads_volumes 等自定义输入后，
        在内部计算压缩视觉词向量并替换占位位置——与原生 pixel_values 流程同构，
        保证训练有梯度、generate 可续步。这里必须覆写基类实现（基类在无
        pixel_values 时会构造假图像，产生错误的 inputs_embeds）。
        """
        return inputs
