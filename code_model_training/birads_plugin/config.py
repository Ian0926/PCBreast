"""BI-RADS 插件配置加载。

配置优先级（低 → 高，后应用者覆盖前者）：
1. 插件默认值 DEFAULTS；
2. 插件默认配置 code_model_training/configs/compressor.json；
3. 环境变量 BI_RADS_CFG 指向的 JSON 文件；
4. 模型/checkpoint 目录下的 compressor.json（该 ckpt 训练时的存档，最具体）。

历史注意：默认配置文件原先最后应用，会**覆盖** checkpoint 存档与 BI_RADS_CFG，
导致"评旧 ckpt 时静默用新参数"（已在 2026-09-12 修正为上面的顺序）。

训练脚本会把当前使用的配置复制到 output_dir，保证续训/推理时参数一致。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

# 插件默认配置路径：code_model_training/configs/compressor.json
DEFAULT_CFG_PATH = Path(__file__).resolve().parent.parent / "configs" / "compressor.json"

DEFAULTS: Dict[str, Any] = {
    "compressed_token_num": 1024,
    "slices_per_group": 3,
    "image_size": 224,
    "compressor_layers": 1,
    "compressor_heads": 8,
    "nii_placeholder_token": "<nii_placeholder>",
    "norm_percentile": [0.5, 99.5],
    # 级联多层融合：视觉塔 hidden_states 索引（浅→深），空 = 旧单级路径（仅 pooler 特征）
    "fusion_layers": [],
    # 体积磁盘缓存目录（默认 code_model_training/cache/volumes，可用 BI_RADS_CACHE_DIR 覆盖）
    "volume_cache_dir": str(Path(__file__).resolve().parent.parent / "cache" / "volumes"),
}


def _load_json(path: Path) -> Dict[str, Any]:
    """读取 JSON 配置；文件不存在或损坏时返回空字典。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        return data
    except (OSError, json.JSONDecodeError):
        return {}


def load_config(model_dir: str | os.PathLike | None = None) -> Dict[str, Any]:
    """加载插件配置（含默认值补全）。

    Args:
        model_dir: 模型/checkpoint 目录；优先读取该目录下的 compressor.json。

    Returns:
        合并后的配置字典。
    """
    cfg: Dict[str, Any] = dict(DEFAULTS)

    # 1. 默认配置（优先级最低，最先铺底）
    cfg.update(_load_json(DEFAULT_CFG_PATH))

    # 2. 环境变量指定路径（显式覆盖，评旧 ckpt / 指定结构时用）
    env_path = os.environ.get("BI_RADS_CFG", "")
    env_cfg = _load_json(Path(env_path)) if env_path else {}
    cfg.update(env_cfg)

    # 3. 模型目录存档配置（最具体：该 ckpt 训练时的结构，优先级最高）
    archive_cfg = _load_json(Path(model_dir) / "compressor.json") if model_dir is not None else {}
    cfg.update(archive_cfg)

    # 4. 结构字段 fusion_layers 采用"最具体的来源说了算"：若最具体的来源存在但
    #    没写该字段（fusion 之前的旧配置），按单级 [] 处理——否则默认配置文件里的
    #    fusion 值会穿透覆盖，把单级 ckpt 误建为融合结构（静默错配）。
    for src_cfg in (archive_cfg, env_cfg):
        if src_cfg:
            if "fusion_layers" not in src_cfg:
                cfg["fusion_layers"] = []
            break

    # 5. 缓存目录环境变量覆盖
    cache_dir = os.environ.get("BI_RADS_CACHE_DIR", "")
    if cache_dir:
        cfg["volume_cache_dir"] = cache_dir

    return cfg


def validate_config(cfg: Dict[str, Any]) -> None:
    """校验配置关键字段是否合法。"""
    num_tokens = cfg.get("compressed_token_num")
    assert isinstance(num_tokens, int) and num_tokens > 0, f"compressed_token_num 非法: {num_tokens}"
    spg = cfg.get("slices_per_group")
    assert isinstance(spg, int) and spg > 0, f"slices_per_group 非法: {spg}"
    assert spg == 3, "slices_per_group 当前必须为 3（3 层打包为 3 通道）"
    image_size = cfg.get("image_size")
    assert isinstance(image_size, int) and image_size > 0, f"image_size 非法: {image_size}"
    token = cfg.get("nii_placeholder_token")
    assert isinstance(token, str) and token, f"nii_placeholder_token 非法: {token}"
    fusion = cfg.get("fusion_layers", [])
    assert isinstance(fusion, list) and all(
        isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in fusion
    ), f"fusion_layers 非法（应为非负整数列表）: {fusion}"
    assert len(set(fusion)) == len(fusion), f"fusion_layers 存在重复层索引: {fusion}"


def check_fusion_compat(model_dir: str | os.PathLike | None, cfg: Dict[str, Any]) -> None:
    """checkpoint 存档与合并配置的 fusion_layers 双向一致性守卫。

    config.py 加载顺序中默认 configs/compressor.json 最后覆盖 checkpoint 存档，
    两个方向的错配都会导致结构静默错误（strict=False 加载不报错但结构错配）：
    - 旧 checkpoint（存档无 fusion_layers 字段）+ 合并配置启用融合 → 误建级联结构；
    - fusion checkpoint（存档启用融合）+ 合并配置被默认文件清空 → 误建单级结构。
    存档存在且记录了 fusion_layers 时要求与合并配置严格相等。
    """
    if model_dir is None:
        return
    archive = _load_json(Path(model_dir) / "compressor.json")
    if not archive:
        return
    if "fusion_layers" not in archive:
        if cfg.get("fusion_layers"):
            raise ValueError(
                f"旧 checkpoint 存档 {Path(model_dir) / 'compressor.json'} 不含 fusion_layers，"
                f"但当前配置启用了 fusion_layers={cfg['fusion_layers']}（来自默认配置或 BI_RADS_CFG 泄漏）。"
                "请清空 configs/compressor.json 中的 fusion_layers 字段，"
                "或评测时将 BI_RADS_CFG 指向该 checkpoint 目录下的 compressor.json。"
            )
        return
    if archive["fusion_layers"] != cfg.get("fusion_layers"):
        raise ValueError(
            f"checkpoint 存档 {Path(model_dir) / 'compressor.json'} 的 "
            f"fusion_layers={archive['fusion_layers']} 与当前配置 "
            f"fusion_layers={cfg.get('fusion_layers')} 不一致（默认 configs/compressor.json "
            "或 BI_RADS_CFG 覆盖了存档），结构错配会导致权重静默缺失。请将 BI_RADS_CFG "
            "指向该 checkpoint 目录下的 compressor.json，或恢复 configs/compressor.json "
            "与存档一致。"
        )


def check_slice_group_compat(model_dir: str | os.PathLike | None, cfg: Dict[str, Any]) -> None:
    """旧 checkpoint 守卫：存档不含 slices_per_group 而合并配置启用分组时拒绝加载。

    slices_per_group 是训练数据结构的关键参数，旧 ckpt（volume_depth 时代）与新配置
    不兼容，必须阻止静默加载。
    """
    if model_dir is None:
        return
    archive = _load_json(Path(model_dir) / "compressor.json")
    if not archive:
        return
    if "slices_per_group" not in archive:
        if cfg.get("slices_per_group"):
            raise ValueError(
                f"旧 checkpoint 存档 {Path(model_dir) / 'compressor.json'} 不含 slices_per_group，"
                f"但当前配置启用了 slices_per_group={cfg['slices_per_group']}。"
                "旧 checkpoint 使用 volume_depth 架构（trilinear 插值到 32 层），"
                "与新方案（按 3-slice 分组打包）完全不兼容，无法加载。"
                "请使用从头训练的 checkpoint。"
            )
        return
    if archive["slices_per_group"] != cfg.get("slices_per_group"):
        raise ValueError(
            f"checkpoint 存档 {Path(model_dir) / 'compressor.json'} 的 "
            f"slices_per_group={archive['slices_per_group']} 与当前配置 "
            f"slices_per_group={cfg.get('slices_per_group')} 不一致。"
        )
