"""改进算法 V2：MPCM 响应 + 局部归一化（CFAR 风格）+ 自适应候选筛选。

相对 V1 的改动：
1. 响应以多尺度 MPCM 为主（对小目标更敏感），可选与 Top-hat 融合；
2. 用局部均值/标准差做局部归一化，抑制云边缘、建筑边缘的高对比度虚警；
3. 阈值后做开运算，保留峰值 >= alpha x 最高峰值的候选（自适应筛选），控制每帧目标数量；
4. 不再硬截断像素占比，阈值由局部响应分布决定。

用法：
    from improved import detect_improved
    mask = detect_improved(img, k=3.0, win=31, topk=50, alpha=0.6)
"""
from __future__ import annotations

import cv2
import numpy as np


def top_hat_response(img: np.ndarray, se_size: int = 9) -> np.ndarray:
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (se_size, se_size))
    return cv2.morphologyEx(img, cv2.MORPH_TOPHAT, se).astype(np.float32)


def _patch_mean(img: np.ndarray, patch: int) -> np.ndarray:
    k = np.ones((patch, patch), np.float32) / float(patch * patch)
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)


def mpcm_response(img: np.ndarray, scales: tuple[int, ...] = (1, 2, 3, 5)) -> np.ndarray:
    """多尺度局部对比度响应（中心 patch 必须比 8 邻居都亮）。"""
    f = img.astype(np.float32)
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
        resp_s = np.min(np.stack(diffs, axis=0), axis=0)
        resp = np.maximum(resp, resp_s)
    return resp.astype(np.float32)


def local_normalize(resp: np.ndarray, win: int = 31) -> np.ndarray:
    """局部均值/标准差归一化（CFAR 思路），抑制大尺度杂波。"""
    mu = cv2.boxFilter(resp, -1, (win, win), borderType=cv2.BORDER_REFLECT)
    mu2 = cv2.boxFilter(resp * resp, -1, (win, win), borderType=cv2.BORDER_REFLECT)
    var = np.maximum(mu2 - mu * mu, 1e-6)
    std = np.sqrt(var)
    return (resp - mu) / (std + 1e-6)


def postprocess(
    mask: np.ndarray,
    resp_n: np.ndarray,
    topk: int = 30,
    area_max: int = 200,
    alpha: float = 0.0,
    open_kernel: int = 3,
) -> np.ndarray:
    """开运算 + 连通域面积筛选 + 候选筛选。

    alpha=0：固定保留峰值最高的 topk 个；
    alpha>0：自适应——保留峰值 >= alpha × 最高峰值的候选，最多 topk 个
    （目标多时自动多留，目标少时自动少留）。
    open_kernel=0 时不做开运算（避免小目标被形态学侵蚀）。
    """
    if open_kernel > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
        m = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    else:
        m = mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    cands: list[tuple[float, int]] = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if 1 <= area <= area_max:
            peak = float(resp_n[labels == i].max())
            cands.append((peak, i))
    cands.sort(key=lambda t: t[0], reverse=True)
    if alpha > 0 and cands:
        maxp = cands[0][0]
        cands = [c for c in cands if c[0] >= alpha * maxp]
    out = np.zeros_like(m)
    for _peak, i in cands[:topk]:
        out[labels == i] = 255
    return out


def detect_improved(
    img: np.ndarray,
    k: float = 3.0,
    win: int = 31,
    topk: int = 50,
    alpha: float = 0.6,
    quantile: float = 0.0,
    area_max: int = 200,
    fuse_tophat: bool = True,
    open_kernel: int = 3,
) -> np.ndarray:
    """改进算法主入口。

    quantile>0：自动阈值——取响应图前 quantile 比例像素作为候选；
    quantile=0：阈值 k（响应 > 均值 + k·std），最终配置 k=3.0；
    alpha>0：自适应候选筛选（峰值 >= alpha × 最高峰值，最多 topk 个），最终配置 alpha=0.6；
    alpha=0：固定候选 topk（旧配置，仅用于对比实验）。
    """
    resp = mpcm_response(img, scales=(1, 2, 3, 5))
    if fuse_tophat:
        th = top_hat_response(img, se_size=9)
        resp = np.maximum(resp, th)
    resp_n = local_normalize(resp, win=win)
    if quantile > 0:
        th_val = float(np.quantile(resp_n, 1.0 - quantile))
        mask = (resp_n > th_val).astype(np.uint8) * 255
    else:
        mask = (resp_n > k).astype(np.uint8) * 255
    return postprocess(mask, resp_n, topk=topk, area_max=area_max, alpha=alpha, open_kernel=open_kernel)
