"""检测结果视频生成（OpenCV mp4v）。"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _to_bgr(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    return frame.copy()


def _mask_boxes(mask: np.ndarray, min_area: int = 1) -> list[tuple[int, int, int, int]]:
    if mask is None:
        return []
    m = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= min_area:
            boxes.append((int(x), int(y), int(w), int(h)))
    return boxes


def annotate_frame(
    frame: np.ndarray,
    det_mask: np.ndarray | None = None,
    gt_mask: np.ndarray | None = None,
    index: int | None = None,
) -> np.ndarray:
    """在原图上叠加：GT=绿色圆环+十字，检测=红色方框+中心点。

    真实弱小目标只有 3~5 像素，直接画小框肉眼几乎不可见，
    因此统一用固定大小的标记（半径 9 像素）保证演示可见。
    """
    vis = _to_bgr(frame)
    # 真值：绿色空心圆 + 十字线
    for (x, y, w, h) in _mask_boxes(gt_mask):
        cx, cy = x + w // 2, y + h // 2
        cv2.circle(vis, (cx, cy), 9, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.line(vis, (cx - 7, cy), (cx + 7, cy), (0, 255, 0), 1, cv2.LINE_AA)
        cv2.line(vis, (cx, cy - 7), (cx, cy + 7), (0, 255, 0), 1, cv2.LINE_AA)
    # 检测：红色方框 + 红色中心点
    det_boxes = _mask_boxes(det_mask)
    for (x, y, w, h) in det_boxes:
        cx, cy = x + w // 2, y + h // 2
        cv2.rectangle(vis, (cx - 9, cy - 9), (cx + 9, cy + 9), (0, 0, 255), 1, cv2.LINE_AA)
        cv2.circle(vis, (cx, cy), 2, (0, 0, 255), -1, cv2.LINE_AA)
    if index is not None:
        cv2.putText(
            vis,
            f"frame={index}  det={len(det_boxes)}  GT=green  DET=red",
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return vis


def make_video(
    frames: list[np.ndarray],
    out_path: str | Path,
    det_masks: list[np.ndarray] | None = None,
    gt_masks: list[np.ndarray] | None = None,
    fps: int = 25,
    annotate: bool = True,
) -> Path:
    """把帧序列（可选叠加检测/GT）写成 mp4 视频。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("frames 为空，无法生成视频")

    if annotate:
        h, w = frames[0].shape[:2]
    else:
        h, w = frames[0].shape[:2]

    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (w, h),
    )
    if not writer.isOpened():
        raise RuntimeError(f"无法创建视频: {out_path}")

    for i, frame in enumerate(frames):
        img = frame
        if annotate:
            det = det_masks[i] if det_masks is not None else None
            gt = gt_masks[i] if gt_masks is not None else None
            img = annotate_frame(frame, det_mask=det, gt_mask=gt, index=i + 1)
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h))
        writer.write(img)

    writer.release()
    return out_path
