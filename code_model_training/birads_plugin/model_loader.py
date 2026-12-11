"""BI-RADS 自定义模型加载器。

在 Qwen3_5Loader 基础上：
1. 加载基座 Qwen3.5-2B（transformers 5.12.1 原生支持）；
2. 挂载视觉 token 压缩器 `model.birads_compressor`（LoRA 训练下由
   `--modules_to_save birads_compressor` 全量训练并随 adapter 保存）；
3. 新增占位 token `<nii_placeholder>` 并扩展词表（通过基类
   `new_special_tokens` 机制，在 load() 中自动 add_special_tokens + resize）；
4. 包装模型 forward 与 prepare_inputs_for_generation，把 NIfTI 视觉计算
   （逐体积过视觉塔 + 压缩 + masked_scatter 替换占位词向量）注入模型前向
   —— 与原生 pixel_values 流程同构，保证训练有梯度、生成可续步；
5. 若模型目录是完整 checkpoint（含 birads_compressor.* 权重），恢复压缩器参数。
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List

import torch
from swift.model.models.qwen import Qwen3_5Loader

from birads_plugin.compressor import VisionTokenCompressor
from birads_plugin.config import check_fusion_compat, check_slice_group_compat, load_config, validate_config

logger = logging.getLogger(__name__)

_MEM_DEBUG = os.environ.get("BIRADS_DEBUG_MEM") == "1"


def _mem_dbg(tag: str) -> None:
    """BIRADS_DEBUG_MEM=1 时打印当前/峰值显存分配，用于定位 OOM。"""
    if not _MEM_DEBUG:
        return
    alloc = torch.cuda.memory_allocated() / 2**30
    peak = torch.cuda.max_memory_allocated() / 2**30
    reserved = torch.cuda.memory_reserved() / 2**30
    print(f"[MEM] {tag}: alloc={alloc:.2f}G peak={peak:.2f}G reserved={reserved:.2f}G", flush=True)


def _embed_dim_from_config(config) -> int:
    """从模型 config 推导压缩器特征维度（视觉输出维度 = LLM hidden_size）。"""
    vision_config = getattr(config, "vision_config", None)
    out_hidden = getattr(vision_config, "out_hidden_size", None) if vision_config is not None else None
    if out_hidden is None:
        out_hidden = getattr(config, "hidden_size", 2048)
    return int(out_hidden)


def _canonical_patches(group_img: torch.Tensor, patch_size: int = 16,
                       temporal_patch_size: int = 2) -> torch.Tensor:
    """将 (3, H, W) 分组图像转换为规范 patch 排列 (n_patches, C*tps*ps*ps)。

    验证：与 Qwen2VLImageProcessor 输出逐位一致（max diff 6e-8）。

    Args:
        group_img: (3, H, W) float32，值域约 [-1, 1]。
        patch_size: ViT patch 尺寸（16）。
        temporal_patch_size: 时间 patch 尺寸（2，静止图复制 2 帧）。

    Returns:
        (H//ps * W//ps * tps, C*tps*ps*ps) = (196, 1536) for 224×224。
    """
    C, H, W = group_img.shape
    ps = patch_size
    tps = temporal_patch_size
    gh = H // (tps * ps)  # 7 for 224
    gw = W // (tps * ps)  # 7 for 224
    # 规范排列：拆网格×patch，交换轴使（t, h, w, c, tps, ps, ps）连续
    patches = (
        group_img.reshape(C, gh, tps, ps, gw, tps, ps)
        .permute(1, 4, 2, 5, 0, 3, 6)     # (gh, gw, tps, tps, C, ps, ps)
        .unsqueeze(5)                       # 插入临时维度用于 tps 复制
        .expand(-1, -1, -1, -1, -1, tps, -1, -1)  # (gh, gw, tps, tps, C, tps, ps, ps)
        .reshape(gh * gw * tps * tps, C * tps * ps * ps)
    )
    return patches.contiguous()


def compute_birads_vision_embeds(
    model: torch.nn.Module,
    volumes: torch.Tensor,
    grid_thw: torch.Tensor,
    num_volumes: torch.Tensor,
    inputs_embeds: torch.Tensor,
    input_ids: torch.Tensor,
    placeholder_id: int,
) -> torch.Tensor:
    """计算自定义视觉词向量并替换占位 token 位置（在模型 forward 内执行，有梯度）。

    Args:
        model: Qwen3_5ForConditionalGeneration 实例（含 birads_compressor）。
        volumes: (B, maxG, 3, H, W) uint8 分组体积（每组 3 个连续 slice 打包）。
        grid_thw: (sumG, 3) int64 每组的网格 [1, H//16, W//16]。
        num_volumes: (B,) 每行有效组数（= 总组数）。
        inputs_embeds: 文本词向量 (B, L, H)。
        input_ids: 输入 token id (B, L)，用于定位占位位置。
        placeholder_id: 占位 token id（输入中占位位置的词向量将被替换）。

    Returns:
        替换后的词向量 (B, L, H)。
    """
    # 视觉塔与压缩器
    visual = getattr(model, "visual", None)
    if visual is None:
        visual = model.model.visual
    compressor = model.birads_compressor
    # 级联多层融合配置（空 = 旧单级路径，仅 pooler 特征）
    fusion_layers: List[int] = list(getattr(compressor, "fusion_layers", []) or [])
    merge_unit = int(visual.spatial_merge_size) ** 2  # pre-merger token 数 / pooler token 数
    visual_dtype = visual.dtype
    device = inputs_embeds.device
    batch_size = volumes.shape[0]

    # 1) 收集所有组的规范 patch：每组 (3, H, W) uint8 → (196, 1536) 规范 patch
    frame_items: List[tuple] = []  # (样本下标, 规范 patch 张量, 该组的 grid_thw)
    grid_idx = 0
    for b in range(batch_size):
        for g in range(int(num_volumes[b])):
            group = volumes[b, g]  # (3, H, W) uint8
            # [0,255] -> [0,1] -> [-1,1]（与 Qwen3.5 image_mean/std=0.5 一致）
            img = group.to(device, dtype=visual_dtype) / 127.5 - 1.0
            patches = _canonical_patches(img)  # (196, 1536)
            frame_items.append((b, patches, grid_thw[grid_idx:grid_idx + 1].to(device)))
            grid_idx += 1
    _mem_dbg(f"patches built: n_groups={len(frame_items)}")
    if _MEM_DEBUG:
        tr = [(n, p.numel()) for n, p in visual.named_parameters() if p.requires_grad]
        print(f"[MEM] trainable visual params: {sum(n for _, n in tr)/1e6:.3f}M in {len(tr)} tensors; "
              f"sample={tr[:3]}", flush=True)

    # 2) 分块过视觉编码器：块内累计不超过该值
    #    每组输出 49 个 pooler token；chunk 上限 32 组（32×49=1568），
    #    对应 32×196=6272 pre-merger token，与旧代码每 chunk 峰值一致。
    g0 = frame_items[0][2].flatten() if frame_items else None
    vol_tokens = int(g0[0] * g0[1] * g0[2] // (visual.spatial_merge_size**2)) if g0 is not None else 0  # = 49
    max_vision_tokens = 1568
    hidden_by_sample: List[List[torch.Tensor]] = [[] for _ in range(batch_size)]
    # 级联融合：[样本][选层序号] = [组片段]（pre-merger 特征，196 token/组）
    layers_by_sample: List[List[List[torch.Tensor]]] = [
        [[] for _ in fusion_layers] for _ in range(batch_size)
    ]
    chunk_frames: List[torch.Tensor] = []
    chunk_grids: List[torch.Tensor] = []
    chunk_sizes: List[int] = []  # 每组 token 数（与 chunk 顺序一致）
    chunk_items: List[tuple] = []  # (样本下标, patch 张量, grid)

    vision_frozen = not any(p.requires_grad for p in visual.parameters())

    def _flush_chunk() -> None:
        """把当前块送入视觉塔，并按组分回对应样本。"""
        if not chunk_frames:
            return
        # 视觉塔整体冻结时用 no_grad 包裹前向：输出只作为压缩器的常数输入，
        # 梯度无需流入视觉塔。否则训练模式下每个 chunk 都会构建计算图并
        # 保留全部激活，显存随 chunk 数线性增长（大记录直接 OOM）。
        ctx = torch.no_grad() if vision_frozen else contextlib.nullcontext()
        with ctx:
            out = visual(
                torch.cat(chunk_frames, dim=0),
                grid_thw=torch.cat(chunk_grids, dim=0),
                output_hidden_states=bool(fusion_layers),
            )
        _mem_dbg(f"chunk#{len(chunk_items)} after visual "
                 f"(train={visual.training} gc={getattr(visual, 'gradient_checkpointing', None)} "
                 f"frozen={vision_frozen})")
        if hasattr(out, "pooler_output"):
            pooler = out.pooler_output
        elif hasattr(out, "last_hidden_state"):
            pooler = out.last_hidden_state
        if _MEM_DEBUG:
            print(f"[MEM]   pooler requires_grad={pooler.requires_grad}", flush=True)
        layer_hs: List[torch.Tensor] = []
        if fusion_layers:
            hs = getattr(out, "hidden_states", None)
            if hs is None:
                raise RuntimeError("视觉塔未返回 hidden_states，无法多层融合")
            layer_hs = [hs[i] for i in fusion_layers]
        start = 0
        for (b, _f, _g), n in zip(chunk_items, chunk_sizes):
            hidden_by_sample[b].append(pooler[start:start + n])
            for li, lh in enumerate(layer_hs):
                layers_by_sample[b][li].append(lh[start * merge_unit:(start + n) * merge_unit])
            start += n
        chunk_frames.clear()
        chunk_grids.clear()
        chunk_sizes.clear()
        chunk_items.clear()

    for item in frame_items:
        if chunk_sizes and (sum(chunk_sizes) + vol_tokens) > max_vision_tokens:
            _flush_chunk()
        chunk_frames.append(item[1])
        chunk_grids.append(item[2])
        chunk_sizes.append(vol_tokens)
        chunk_items.append(item)
    _flush_chunk()

    # 3) 每样本拼接该样本全部体积的 token，级联压缩到固定数量
    visions: List[torch.Tensor] = []
    for b in range(batch_size):
        hidden = torch.cat(hidden_by_sample[b], dim=0)  # (S_b, 2048)
        if layers_by_sample[b]:
            layer_tokens = [torch.cat(per_layer, dim=0) for per_layer in layers_by_sample[b]]
            visions.append(compressor(hidden, layer_tokens))
        else:
            visions.append(compressor(hidden))  # (compressed_token_num, 2048)
    vision_embeds = torch.cat(visions, dim=0)  # (B * num_tokens, 2048)
    _mem_dbg(f"compressor done: out={tuple(vision_embeds.shape)} rg={vision_embeds.requires_grad}")

    # 4) 替换占位 token 位置（mask 数量 == vision_embeds 行数，masked_scatter 保证对齐）
    mask = (input_ids == placeholder_id).unsqueeze(-1).expand_as(inputs_embeds)
    out_embeds = inputs_embeds.masked_scatter(mask, vision_embeds.to(inputs_embeds.dtype))
    _mem_dbg("masked_scatter done")
    return out_embeds


class BiRADSQwen3_5Loader(Qwen3_5Loader):
    """BI-RADS Qwen3.5 加载器：加载基座模型后挂载压缩器、包装前向并处理占位 token。"""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # 配置（模型目录存档配置优先）
        self.birads_cfg: Dict[str, Any] = load_config(self.model_info.model_dir)
        # 旧 checkpoint 守卫：存档未记录 fusion_layers 而合并配置启用融合时直接报错
        check_fusion_compat(self.model_info.model_dir, self.birads_cfg)
        # 旧 checkpoint 守卫：存档不含 slices_per_group 时拒绝加载
        check_slice_group_compat(self.model_info.model_dir, self.birads_cfg)
        validate_config(self.birads_cfg)
        # 注册新增占位 token（基类 load() 中自动执行 add_special_tokens + resize 词表）
        self.new_special_tokens = [self.birads_cfg["nii_placeholder_token"]]

    def load(self):
        """加载模型与处理器，并挂载压缩器、包装前向。"""
        model, processor = super().load()
        if model is not None:
            self._attach_compressor(model)
            self._patch_forward(model, processor)
            self._restore_compressor_weights(model)
        return model, processor

    def _attach_compressor(self, model: torch.nn.Module) -> None:
        """创建并挂载视觉 token 压缩器到模型。"""
        cfg = self.birads_cfg
        vision_config = getattr(model.config, "vision_config", None)
        vision_hidden_dim = int(getattr(vision_config, "hidden_size", 1024))
        merge_size = int(getattr(vision_config, "spatial_merge_size", 2))
        depth = int(getattr(vision_config, "depth", 0))
        fusion_layers = list(cfg.get("fusion_layers") or [])
        if fusion_layers:
            # hidden_states 长度为 depth+1（[0]=patch embedding，[i]=第 i 个 block 输出）
            assert all(0 <= i <= depth for i in fusion_layers), (
                f"fusion_layers {fusion_layers} 超出视觉塔范围 [0, {depth}]"
            )
        compressor = VisionTokenCompressor(
            embed_dim=_embed_dim_from_config(model.config),
            compressed_token_num=int(cfg["compressed_token_num"]),
            num_layers=int(cfg.get("compressor_layers", 1)),
            num_heads=int(cfg.get("compressor_heads", 8)),
            fusion_layers=fusion_layers,
            vision_hidden_dim=vision_hidden_dim,
            spatial_merge_size=merge_size,
        )
        model.birads_compressor = compressor
        # 对齐模型设备与精度（推理路径没有 accelerate prepare，需手动搬设备）
        ref_param = next(model.parameters())
        compressor.to(device=ref_param.device, dtype=ref_param.dtype)
        logger.info(
            "已挂载 birads_compressor: num_tokens=%d embed_dim=%d stages=%d heads=%d fusion_layers=%s",
            compressor.compressed_token_num,
            compressor.embed_dim,
            len(compressor.blocks),
            compressor.blocks[0].cross_attn.num_heads if compressor.blocks else 0,
            compressor.fusion_layers,
        )

    def _patch_forward(self, model: torch.nn.Module, processor) -> None:
        """包装 model.forward 与 prepare_inputs_for_generation，注入 NIfTI 视觉计算。

        注意：包装函数的签名必须与原 forward 完全一致并显式声明 birads_* 三个
        自定义键——transformers generate 的 _validate_model_kwargs 会根据实例
        forward/pig 的签名做 model_kwargs 白名单校验，若用 *args/**kwargs 兜底
        会把 mm_token_type_ids 等标准键误判为"未使用"而报错。
        """
        from types import MethodType

        placeholder_id = self._get_tokenizer(processor).convert_tokens_to_ids(
            self.birads_cfg["nii_placeholder_token"])
        model._birads_placeholder_id = placeholder_id

        orig_forward = model.forward

        def wrapped_forward(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            labels=None,
            pixel_values=None,
            pixel_values_videos=None,
            image_grid_thw=None,
            video_grid_thw=None,
            mm_token_type_ids=None,
            logits_to_keep=0,
            # 自定义视觉输入（显式声明以通过 generate 的 model_kwargs 校验）
            birads_volumes=None,
            birads_grid_thw=None,
            birads_num_volumes=None,
            **kwargs,
        ):
            """包装前向：存在 birads_volumes 时注入压缩视觉词向量，否则原样转发。"""
            if birads_volumes is not None and input_ids is not None:
                # 计算文本词向量并注入压缩后的视觉 token
                inputs_embeds = self.model.language_model.embed_tokens(input_ids)
                inputs_embeds = compute_birads_vision_embeds(
                    self, birads_volumes, birads_grid_thw, birads_num_volumes,
                    inputs_embeds, input_ids, self._birads_placeholder_id)
                input_ids = None
            return orig_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                labels=labels,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )

        orig_pig = model.prepare_inputs_for_generation

        def wrapped_pig(
            self,
            input_ids,
            past_key_values=None,
            attention_mask=None,
            inputs_embeds=None,
            position_ids=None,
            use_cache=True,
            pixel_values=None,
            pixel_values_videos=None,
            image_grid_thw=None,
            video_grid_thw=None,
            is_first_iteration=False,
            # 自定义视觉输入（显式声明以通过 generate 的 model_kwargs 校验）
            birads_volumes=None,
            birads_grid_thw=None,
            birads_num_volumes=None,
            **kwargs,
        ):
            # 与原生 pixel_values 流程一致：非首步置空视觉输入，避免重复编码
            if not is_first_iteration and use_cache:
                birads_volumes = None
                birads_grid_thw = None
                birads_num_volumes = None
            return orig_pig(
                input_ids,
                past_key_values=past_key_values,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                use_cache=use_cache,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                is_first_iteration=is_first_iteration,
                birads_volumes=birads_volumes,
                birads_grid_thw=birads_grid_thw,
                birads_num_volumes=birads_num_volumes,
                **kwargs,
            )

        model.forward = MethodType(wrapped_forward, model)
        model.prepare_inputs_for_generation = MethodType(wrapped_pig, model)
        logger.info("已包装 model.forward / prepare_inputs_for_generation（占位 token id=%d）", placeholder_id)

    def _restore_compressor_weights(self, model: torch.nn.Module) -> None:
        """从完整 checkpoint 恢复压缩器权重（续训 / 以全量 ckpt 为起始模型）。

        LoRA adapter 方式保存的权重由 peft modules_to_save 机制在加载 adapter 时恢复；
        这里处理模型目录含完整权重的情况，支持两种存储形态：
        - 单文件 `model.safetensors` / `pytorch_model.bin`；
        - 分片 `model.safetensors.index.json` + `model-0000X-of-0000N.safetensors`
          （全量 checkpoint 默认按 5GB 分片）。

        分片场景必须按 index 定位分片——否则压缩器会静默停留在随机初始化
        （症状：以对齐 ckpt 起训时压缩器"重置"，日志出现 `birads_compressor.* | UNEXPECTED`）。
        """
        prefix = "birads_compressor."
        model_dir = Path(self.model_info.model_dir)
        single = next((model_dir / f for f in ("model.safetensors", "pytorch_model.bin")
                       if (model_dir / f).is_file()), None)
        index = next((model_dir / f for f in ("model.safetensors.index.json",
                                              "pytorch_model.bin.index.json")
                      if (model_dir / f).is_file()), None)
        comp_sd: Dict[str, torch.Tensor] = {}
        src: Path | None = None
        try:
            if single is not None:
                src = single
                if single.suffix == ".safetensors":
                    from safetensors.torch import load_file

                    state_dict = load_file(str(single))
                else:
                    state_dict = torch.load(single, map_location="cpu", weights_only=True)
                comp_sd = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
            elif index is not None:
                src = index
                from safetensors import safe_open

                weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
                shards = sorted({fname for key, fname in weight_map.items() if key.startswith(prefix)})
                for shard in shards:
                    # 只读压缩器张量，避免整片加载（单片约 5GB）
                    with safe_open(str(model_dir / shard), framework="pt") as f:
                        comp_sd.update({
                            k[len(prefix):]: f.get_tensor(k)
                            for k in f.keys() if k.startswith(prefix)
                        })
        except Exception as e:  # noqa: BLE001
            logger.warning("读取 checkpoint %s 失败: %s", src, e)
            return
        if comp_sd:
            model_keys = set(model.birads_compressor.state_dict().keys())
            ckpt_keys = set(comp_sd.keys())
            if ckpt_keys != model_keys:
                # 结构不一致：不直接 raise（LoRA 评测时适配器会覆盖压缩器，硬报错会误伤），
                # 但必须大声告警——缺失张量会停在随机初始化，续训/评测结果不可信。
                missing = sorted(model_keys - ckpt_keys)
                extra = sorted(ckpt_keys - model_keys)
                logger.error(
                    "%s 的 birads_compressor 结构与当前配置不一致：缺失 %d 键（例 %s）、多余 %d 键（例 %s）。"
                    "缺失张量将停在随机初始化（strict=False 静默半加载）；若本次是「以该 ckpt 为起点续训/评测」"
                    "请先修正结构：BI_RADS_CFG 指向该 ckpt 对应 run 目录的 compressor.json，"
                    "或用 FUSION_LAYERS 指定正确结构（单级 = 空）。",
                    src, len(missing), missing[:2], len(extra), extra[:2],
                )
            model.birads_compressor.load_state_dict(comp_sd, strict=False)
            logger.info("已从 %s 恢复 birads_compressor 权重（%d 个张量）", src, len(comp_sd))
        elif single is not None:
            logger.info("checkpoint %s 不含 birads_compressor 权重，压缩器保持随机初始化", single)
