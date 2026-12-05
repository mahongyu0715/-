"""红外弱小目标检测评价指标。

提供：
- pixel_confusion: 像素级 TP/FP/FN 统计
- detection_metrics: 像素级 Pd / Fa / F1
- target_level_match: 目标级匹配（连通域中心距离匹配），返回 TP/FP/FN
- roc_points: 扫描阈值生成 ROC 点
"""
from __future__ import annotations

import cv2
import numpy as np


def _as_mask(mask: np.ndarray) -> np.ndarray:
    """统一成 0/1 二值掩码。"""
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    return (mask > 0).astype(np.uint8)


def pixel_confusion(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int, int]:
    """返回 (TP, FP, FN) 像素数。"""
    p = _as_mask(pred).astype(bool)
    g = _as_mask(gt).astype(bool)
    tp = int(np.logical_and(p, g).sum())
    fp = int(np.logical_and(p, ~g).sum())
    fn = int(np.logical_and(~p, g).sum())
    return tp, fp, fn


def detection_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """像素级检测指标。

    Pd  = TP / (TP + FN)       检测率
    Fa  = FP / 总像素数         虚警率（像素级，单位 1e-6 或 1e-3 更直观）
    F1  = 2·P·R/(P+R)，P=R=Pd
    """
    tp, fp, fn = pixel_confusion(pred, gt)
    total = gt.size
    pd = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fa = fp / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = pd
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Pd": float(pd),
        "Fa": float(fa),
        "Fa_1e-3": float(fa * 1e3),  # 千分比，论文里常写成 ×10^-3
        "F1": float(f1),
    }


def _target_centroids(mask: np.ndarray, min_area: int = 1) -> np.ndarray:
    """连通域中心列表，返回 (N,2) float 数组，列顺序 (x, y)。"""
    m = _as_mask(mask)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    centers = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            centers.append(cents[i])
    return np.asarray(centers, dtype=np.float32).reshape(-1, 2)


def target_level_match(
    pred: np.ndarray,
    gt: np.ndarray,
    match_dist: float = 4.0,
    min_area: int = 1,
) -> dict:
    """目标级匹配：预测连通域中心与 GT 中心距离 <= match_dist 视为命中。

    match_dist 默认 4 像素（弱小目标常用于评估的容差）。
    返回 TP/FP/FN 目标数以及 Pd / Fa（每帧每目标）。
    """
    pc = _target_centroids(pred, min_area)
    gc = _target_centroids(gt, min_area)
    used_pred = set()
    used_gt = set()
    tp = 0
    for gi, g in enumerate(gc):
        best = None
        best_d = match_dist + 1e-6
        for pi, p in enumerate(pc):
            if pi in used_pred:
                continue
            d = float(np.linalg.norm(p - g))
            if d < best_d:
                best_d = d
                best = pi
        if best is not None:
            used_pred.add(best)
            used_gt.add(gi)
            tp += 1
    fp = len(pc) - tp
    fn = len(gc) - tp
    pd = tp / len(gc) if len(gc) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = pd
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "N_pred": len(pc),
        "N_gt": len(gc),
        "Pd": float(pd),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
    }


def roc_points(
    response: np.ndarray,
    gt: np.ndarray,
    ks: np.ndarray | None = None,
) -> list[dict]:
    """对响应图按不同阈值 k（均值 + k·std）扫描，得到 ROC 点。"""
    if ks is None:
        ks = np.arange(1.0, 8.0, 0.25)
    mu, sigma = float(response.mean()), float(response.std())
    points = []
    g = _as_mask(gt).astype(bool)
    total_pixels = g.size
    gt_pos = int(g.sum())
    for k in ks:
        th = mu + k * sigma
        pred = response > th
        tp = int(np.logical_and(pred, g).sum())
        fp = int(np.logical_and(pred, ~g).sum())
        pd = tp / gt_pos if gt_pos > 0 else 0.0
        fa = fp / total_pixels if total_pixels > 0 else 0.0
        points.append({"k": float(k), "Pd": float(pd), "Fa": float(fa)})
    return points
