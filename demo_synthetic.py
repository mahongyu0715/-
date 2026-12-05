"""合成红外小目标序列，用于在没有数据集时验证算法与评价流程。

运行：
    python demo_synthetic.py
输出：
    results/demo_tophat.mp4
    results/demo_mpcm.mp4
    results/demo_frame_20.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from algorithms import detect_mpcm, detect_top_hat  # noqa: E402
from metrics import detection_metrics, target_level_match  # noqa: E402
from video import annotate_frame, make_video  # noqa: E402


def _make_background(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 90 + 20 * np.sin(xx / 55.0) + 15 * np.cos(yy / 70.0)
    cloud = cv2.GaussianBlur(rng.normal(0, 18, (h, w)).astype(np.float32), (0, 0), 25)
    noise = rng.normal(0, 3.0, (h, w)).astype(np.float32)
    img = base + cloud + noise
    return np.clip(img, 0, 255).astype(np.uint8)


def _draw_target(img: np.ndarray, cx: int, cy: int, amp: float, size: int) -> np.ndarray:
    """在图像上叠加一个小的二维高斯斑点，返回 (图像, 掩码)。"""
    out = img.copy()
    mask = np.zeros_like(img)
    if size <= 1:
        out[cy, cx] = min(255, int(out[cy, cx]) + int(amp))
        mask[cy, cx] = 255
        return out, mask
    sigma = size / 3.0
    yy, xx = np.mgrid[-size : size + 1, -size : size + 1].astype(np.float32)
    blob = amp * np.exp(-(xx**2 + yy**2) / (2 * sigma * sigma))
    x0, x1 = cx - size, cx + size + 1
    y0, y1 = cy - size, cy + size + 1
    h, w = img.shape
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return out, mask
    region = out[y0:y1, x0:x1].astype(np.float32) + blob
    out[y0:y1, x0:x1] = np.clip(region, 0, 255).astype(np.uint8)
    mask[y0:y1, x0:x1] = (blob > amp * 0.5).astype(np.uint8) * 255
    return out, mask


def main() -> None:
    rng = np.random.default_rng(7)
    h, w = 512, 640
    n_frames = 20
    bg = _make_background(h, w, rng)

    frames, gts = [], []
    for i in range(n_frames):
        img = bg.copy()
        cx = 80 + 18 * i
        cy = 120 + int(40 * np.sin(i / 2.0))
        img, gt = _draw_target(img, cx, cy, amp=55, size=2)
        # 第二个更弱的点目标
        img, gt2 = _draw_target(img, 480, 380 - i * 3, amp=38, size=2)
        gt = np.maximum(gt, gt2)
        frames.append(img)
        gts.append(gt)

    det_hat = [detect_top_hat(f, se_size=9, k=4.5, max_ratio=0.002) for f in frames]
    det_mpcm = [detect_mpcm(f, scales=(1, 2, 3, 5), k=4.5, max_ratio=0.002) for f in frames]

    def summarize(name: str, dets: list[np.ndarray]) -> None:
        px = [detection_metrics(d, g) for d, g in zip(dets, gts)]
        tg = [target_level_match(d, g, match_dist=4.0) for d, g in zip(dets, gts)]
        pd_px = np.mean([m["Pd"] for m in px])
        fa_px = np.mean([m["Fa_1e-3"] for m in px])
        f1 = np.mean([m["F1"] for m in px])
        pd_tg = np.mean([m["Pd"] for m in tg])
        print(
            f"[{name}] 像素级 Pd={pd_px:.3f}  Fa×1e-3={fa_px:.3f}  F1={f1:.3f} | "
            f"目标级 Pd={pd_tg:.3f}"
        )

    summarize("Top-hat", det_hat)
    summarize("MPCM", det_mpcm)

    out_dir = ROOT / "results"
    make_video(frames, out_dir / "demo_tophat.mp4", det_masks=det_hat, gt_masks=gts, fps=10)
    make_video(frames, out_dir / "demo_mpcm.mp4", det_masks=det_mpcm, gt_masks=gts, fps=10)

    vis = annotate_frame(frames[19], det_mask=det_hat[19], gt_mask=gts[19], index=20)
    cv2.imwrite(str(out_dir / "demo_frame_20.png"), vis)
    print(f"视频与样例已输出到: {out_dir}")


if __name__ == "__main__":
    main()
