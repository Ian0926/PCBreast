"""NIfTI 序列加载与预处理（3-slice 分组方案）。

保留 axis2（S-I 切片轴）原生层数，axis0/1 bilinear resize 到 224×224。
每 3 个连续 slice 打包为 3 通道图像（RGB 风格），不足时复制最后一 slice。
不再使用 trilinear 插值压缩 z 轴。

关键设计：
- 每个序列独立归一化（百分位裁剪，大数组上用 numpy 分位估计，torch.quantile
  对超过 2^24 元素的大体积会报错）；
- 序列数 N 是动态的：缺失/加载失败的序列直接跳过（不生成零体积兜底），
  压缩器输出 token 数固定为 compressed_token_num，与输入组数无关；
- 输出为 uint8（省内存），前向时再转回 float 并做 (x-0.5)/0.5 归一化；
- 磁盘缓存：预处理结果按记录缓存为 (total_G, 3, H, W) .pt 文件。
"""

from __future__ import annotations

import hashlib
import json
import logging
from math import ceil
from pathlib import Path
from typing import Any, Dict, List, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _load_nifti_array(path: str) -> np.ndarray:
    """读取 NIfTI 文件并返回 float32 数组（RAS 定向，去除多余维度）。

    Args:
        path: NIfTI 文件路径。

    Returns:
        3D float32 数组，形状 (R, A, S)：canonical RAS 定向后 axis0/1 为平面内
        （左右/前后），axis2 (S) 为切片轴（S-I）原生层数。
    """
    nii = nib.load(path)
    # 统一到 RAS 定向（与 ClinFusion 的 Orientationd(axcodes="RAS") 一致）
    nii = nib.as_closest_canonical(nii)
    data = np.asarray(nii.get_fdata(dtype=np.float32), dtype=np.float32)
    # 若存在时间维（4D），取第一个时相
    while data.ndim > 3:
        data = data[..., 0]
    return data


def _percentile(arr: np.ndarray, norm_percentile: List[float]) -> Tuple[float, float]:
    """大数组上的分位估计：等间隔抽样后计算百分位，避免全量排序。"""
    lo, hi = norm_percentile
    n_total = arr.size
    stride = max(1, n_total // (4 * 10**6))
    sample = arr.ravel()[::stride]
    v_lo, v_hi = np.percentile(sample, [lo, hi])
    return float(v_lo), float(v_hi)


def _pack_groups(slices: torch.Tensor, slices_per_group: int) -> torch.Tensor:
    """将连续 slice 打包为 (G, 3, H, W) 的组，不足时补齐。

    Args:
        slices: (S, H, W) float32，值域 [0, 1]，S 为切片数。
        slices_per_group: 每组 slice 数（当前固定为 3）。

    Returns:
        (G, 3, H, W) float32，值域 [0, 1]。
    """
    S = slices.shape[0]
    n_groups = ceil(S / slices_per_group)
    total = n_groups * slices_per_group
    pad_count = total - S
    if pad_count > 0:
        # 复制最后一 slice 补齐
        pad = slices[-1:].repeat(pad_count, 1, 1)
        slices = torch.cat([slices, pad], dim=0)
    return slices.view(n_groups, slices_per_group, *slices.shape[1:])


def load_volume(
    path: str,
    image_size: int,
    norm_percentile: List[float],
    slices_per_group: int = 3,
) -> torch.Tensor:
    """加载单个 MRI 序列，按 3-slice 分组打包为 (G, 3, H, W) uint8。

    Args:
        path: NIfTI 文件路径。
        image_size: 目标 H×W。
        norm_percentile: 归一化百分位范围。
        slices_per_group: 每组 slice 数（当前固定为 3）。

    Returns:
        uint8 张量 (G, 3, image_size, image_size)，值域 [0, 255]（对应 [0,1]）。
    """
    data = _load_nifti_array(path)
    # 逐序列百分位归一化到 [0, 1]
    v_lo, v_hi = _percentile(data, norm_percentile)
    if v_hi - v_lo < 1e-6:
        # 全常数体积：生成零分组（切片轴 = axis2）
        n_slices = data.shape[2]
        n_groups = ceil(n_slices / slices_per_group)
        return torch.zeros((n_groups, 3, image_size, image_size), dtype=torch.uint8)

    data = np.clip(data, v_lo, v_hi)
    data = (data - v_lo) / (v_hi - v_lo)
    tensor = torch.from_numpy(np.ascontiguousarray(data)).float()  # (R, A, S)
    # 切片轴（S-I，canonical 后为 axis2）前置 → (S, R, A)
    tensor = tensor.permute(2, 0, 1)

    # 仅对平面内空间维 (R, A) 做 bilinear resize，切片轴 S 保持不变。
    # unsqueeze(0) 后视为 (N=1, C=S, H=R, W=A)，interpolate 只改 (H, W)。
    tensor = tensor.unsqueeze(0)
    tensor = F.interpolate(tensor, size=(image_size, image_size), mode="bilinear", align_corners=False)
    tensor = tensor.squeeze(0)  # (S, image_size, image_size)

    # 分组打包：每 slices_per_group 个连续 slice 一组
    groups = _pack_groups(tensor, slices_per_group)  # (G, 3, H, W)

    return (groups.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)


def _cache_key(nifti_paths: List[str], cfg: Dict[str, Any]) -> str:
    """缓存键：记录路径 + 预处理参数，参数变化自动失效。"""
    parts = {
        "paths": nifti_paths,
        "groups_of": int(cfg.get("slices_per_group", 3)),
        "image_size": int(cfg["image_size"]),
        "percentile": list(cfg.get("norm_percentile", [0.5, 99.5])),
    }
    raw = json.dumps(parts, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.md5(raw).hexdigest()


def _load_from_cache(cache_path: Path) -> torch.Tensor | None:
    """从磁盘缓存读取分组体积（(total_G, 3, H, W) uint8），失败返回 None。"""
    try:
        data = torch.load(cache_path, map_location="cpu", weights_only=True)
        if isinstance(data, torch.Tensor) and data.dtype == torch.uint8:
            return data
    except Exception as e:  # noqa: BLE001
        logger.warning("读取缓存 %s 失败: %s", cache_path, e)
    return None


def _save_to_cache(cache_path: Path, groups: torch.Tensor) -> None:
    """写磁盘缓存（原子写：先写 .tmp 再 rename）。"""
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
        torch.save(groups, tmp_path)
        tmp_path.replace(cache_path)
    except Exception as e:  # noqa: BLE001
        logger.warning("写缓存 %s 失败: %s", cache_path, e)


def preprocess_record(nifti_paths: List[str], cfg: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
    """预处理一条记录的全部 MRI 序列（优先读磁盘缓存）。

    按 JSONL 中给定的顺序处理；缺失/加载失败的序列直接跳过（不兜底零体积），
    各序列的 group 在 dim0 拼接，最终输出 (total_G, 3, H, W)。

    Args:
        nifti_paths: 该记录的 NIfTI 路径列表（保持 JSONL 中的顺序）。
        cfg: 插件配置（slices_per_group / image_size / norm_percentile / volume_cache_dir）。

    Returns:
        groups: uint8 张量 (total_G, 3, image_size, image_size)。
        grid_thw: int64 张量 (total_G, 3)，每行 [1, image_size//16, image_size//16]，
                  每组对应 Qwen3.5 视觉编码器的一帧（temporal=1, 14×14 块）。
    """
    slices_per_group = int(cfg.get("slices_per_group", 3))
    image_size = int(cfg["image_size"])
    norm_percentile = list(cfg.get("norm_percentile", [0.5, 99.5]))
    cache_dir = cfg.get("volume_cache_dir")
    cache_path = Path(cache_dir) / f"{_cache_key(nifti_paths, cfg)}.pt" if cache_dir else None

    # 磁盘缓存命中：直接返回
    if cache_path is not None and cache_path.is_file():
        groups = _load_from_cache(cache_path)
        if groups is not None:
            t, h, w = 1, image_size // 16, image_size // 16
            grid_thw = torch.tensor([[t, h, w]] * groups.shape[0], dtype=torch.int64)
            return groups, grid_thw

    all_groups: List[torch.Tensor] = []
    skipped = 0
    for path in nifti_paths:
        try:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
            all_groups.append(load_volume(path, image_size, norm_percentile, slices_per_group))
        except Exception as e:  # noqa: BLE001
            skipped += 1
            logger.warning("跳过序列 %s: %s", path, e)
    if not all_groups:
        raise ValueError(f"记录中没有任何可用的 NIfTI 序列: {nifti_paths}")
    if skipped:
        logger.info("记录 %d 个序列中跳过 %d 个不可用序列", len(nifti_paths), skipped)

    groups_t = torch.cat(all_groups, dim=0)  # (total_G, 3, image_size, image_size)

    # 写磁盘缓存
    if cache_path is not None:
        _save_to_cache(cache_path, groups_t.contiguous())

    t, h, w = 1, image_size // 16, image_size // 16
    grid_thw = torch.tensor([[t, h, w]] * groups_t.shape[0], dtype=torch.int64)
    return groups_t, grid_thw