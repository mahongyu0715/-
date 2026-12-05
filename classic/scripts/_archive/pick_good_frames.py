"""从测试集中筛选算法表现好的帧，生成演示用拼图。

筛选标准：检测命中全部真值目标、且虚警数 <= 1。
输出：
    results/demo_frames/frame_*.png
    results/demo_frames/good_frames_summary.png（2x5 拼图）
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from improved import detect_improved  # noqa: E402
from metrics import target_level_match  # noqa: E402
from video import annotate_frame  # noqa: E402

DATA = ROOT.parent / "data" / "IRDST_real"
OUT = ROOT / "results" / "demo_frames"
MAX_SCAN = 3000
NEED = 10


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    img_dir = DATA / "images" / "test"
    mask_dir = DATA / "masks" / "test"
    paths = sorted(img_dir.iterdir())[:MAX_SCAN]

    picked = []
    for p in paths:
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        mk = cv2.imread(str(mask_dir / p.name), cv2.IMREAD_GRAYSCALE)
        if im is None or mk is None:
            continue
        gt = (mk > 0).astype(np.uint8) * 255
        det = detect_improved(im, k=3.0, win=31, topk=5)
        tg = target_level_match(det, gt)
        n_det, _, stats, _ = cv2.connectedComponentsWithStats((det > 0).astype(np.uint8), 8)
        n_det = max(0, n_det - 1)
        n_gt = tg["N_gt"]
        if n_gt == 0:
            continue
        false_alarm = n_det - tg["TP"]
        if tg["TP"] == n_gt and false_alarm <= 1:
            picked.append((p, im, gt, det))
        if len(picked) >= NEED * 3:
            break

    print(f"扫描 {min(len(paths), MAX_SCAN)} 帧，找到 {len(picked)} 个表现好的帧")
    chosen = picked[:NEED]
    for i, (p, im, gt, det) in enumerate(chosen):
        vis = annotate_frame(im, det_mask=det, gt_mask=gt, index=i + 1)
        cv2.imwrite(str(OUT / f"frame_{i + 1:02d}.png"), vis)
        print(f"  {i + 1:02d}: {p.name}")

    # 2x5 拼图
    if chosen:
        tiles = [cv2.imread(str(OUT / f"frame_{i + 1:02d}.png")) for i in range(len(chosen))]
        h = min(t.shape[0] for t in tiles)
        w = min(t.shape[1] for t in tiles)
        tiles = [cv2.resize(t, (w, h)) for t in tiles]
        canvas = np.full((h * 2, w * 5, 3), 255, np.uint8)
        for i, t in enumerate(tiles):
            r, c = divmod(i, 5)
            canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = t
        canvas = cv2.resize(canvas, (w * 5 // 2, h * 2 // 2))
        cv2.imwrite(str(OUT / "good_frames_summary.png"), canvas)
        print("拼图:", OUT / "good_frames_summary.png")


if __name__ == "__main__":
    main()
