"""红外弱小目标检测：传统基线算法。

约定：
- 输入为单通道 uint8 灰度图（红外图）。
- 输出为响应图 float32（越大越像目标）或二值掩码 uint8（0/255）。

包含：
1. top_hat_response   —— 白顶帽（形态学滤波）响应
2. mpcm_saliency      —— 多尺度局部对比度（MPCM）响应
3. adaptive_threshold —— 基于统计量的自适应阈值分割
4. detect_top_hat / detect_mpcm —— 直接出检测掩码
"""
from __future__ import annotations

import cv2
import numpy as np


def top_hat_response(img_gray: np.ndarray, se_size: int = 9) -> np.ndarray:
    """白顶帽响应：img - opening(img)，突出比背景亮的小目标。

    se_size 建议取目标尺寸的 2~3 倍（小目标常用 5/9/11）。
    """
    if img_gray.ndim == 3:
        img_gray = cv2.cvtColor(img_gray, cv2.COLOR_BGR2GRAY)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (se_size, se_size))
    return cv2.morphologyEx(img_gray, cv2.MORPH_TOPHAT, se).astype(np.float32)


def _patch_mean(img: np.ndarray, patch: int) -> np.ndarray:
    """用 box filter 求每个像素所在 patch 的均值。"""
    k = np.ones((patch, patch), np.float32) / float(patch * patch)
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)


def mpcm_saliency(img_gray: np.ndarray, scales: tuple[int, ...] = (1, 2, 3, 5)) -> np.ndarray:
    """多尺度局部对比度（MPCM）响应。

    对每个尺度 s：以像素为中心取 s×s patch 均值图，与周围 8 个邻居
    patch 的均值比较；只有中心 patch 比四周都亮时响应才为正。
    多尺度取逐像素最大值。实现对应 MPCM 论文的 patch 对比公式：
    C = max_s min_i [m_0^s - m_i^s]。
    """
    if img_gray.ndim == 3:
        img_gray = cv2.cvtColor(img_gray, cv2.COLOR_BGR2GRAY)
    f = img_gray.astype(np.float32)

    resp = np.zeros_like(f)
    for s in scales:
        mean_map = _patch_mean(f, s)
        diffs = []
        for dy in (-s, 0, s):
            for dx in (-s, 0, s):
                if dy == 0 and dx == 0:
                    continue
                shifted = np.roll(np.roll(mean_map, dy, axis=0), dx, axis=1)
                diffs.append(mean_map - shifted)
        stack = np.stack(diffs, axis=0)
        # 中心 patch 必须比所有邻居都亮：取 8 个对比度的最小值
        resp_s = np.min(stack, axis=0)
        resp = np.maximum(resp, resp_s)
    return resp.astype(np.float32)


def adaptive_threshold(
    response: np.ndarray,
    k: float = 3.0,
    min_value: float = 0.0,
    max_ratio: float | None = None,
) -> np.ndarray:
    """基于响应图均值 + k·标准差的自适应阈值分割。

    max_ratio: 可选，限制掩码像素占比上限（防止阈值过低时虚警爆炸）。
    """
    mu, sigma = float(response.mean()), float(response.std())
    th = mu + k * sigma
    th = max(th, min_value)
    mask = (response > th).astype(np.uint8) * 255
    if max_ratio is not None and response.size > 0:
        ratio = float(mask.mean() / 255.0)
        if ratio > max_ratio:
            # 按分位数重新取阈值
            th = float(np.quantile(response, 1.0 - max_ratio))
            mask = (response > th).astype(np.uint8) * 255
    return mask


def detect_top_hat(
    img_gray: np.ndarray,
    se_size: int = 9,
    k: float = 3.0,
    max_ratio: float = 0.01,
) -> np.ndarray:
    """Top-hat 基线：响应 + 自适应阈值。"""
    return adaptive_threshold(top_hat_response(img_gray, se_size), k=k, max_ratio=max_ratio)


def detect_mpcm(
    img_gray: np.ndarray,
    scales: tuple[int, ...] = (1, 2, 3, 5),
    k: float = 3.0,
    max_ratio: float = 0.01,
) -> np.ndarray:
    """MPCM 基线：多尺度对比度 + 自适应阈值。"""
    return adaptive_threshold(mpcm_saliency(img_gray, scales), k=k, max_ratio=max_ratio)
