"""快速参数扫描：合成图上的阈值/杂波抑制参数。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from algorithms import detect_top_hat  # noqa: E402
from demo_synthetic import _draw_target, _make_background  # noqa: E402
from metrics import target_level_match  # noqa: E402

rng = np.random.default_rng(7)
h, w = 512, 640
bg = _make_background(h, w, rng)
img = bg.copy()
img, gt = _draw_target(img, 200, 150, amp=55, size=2)
img, gt2 = _draw_target(img, 480, 380, amp=38, size=2)
gt = np.maximum(gt, gt2)

for k in (3.0, 4.0, 4.5, 5.0):
    for ratio in (0.001, 0.002, 0.004):
        d = detect_top_hat(img, se_size=9, k=k, max_ratio=ratio)
        m = target_level_match(d, gt, match_dist=4.0)
        n = int((d > 0).sum())
        print(
            "k=%.1f ratio=%.3f: 检测目标=%d TP=%d Pd=%.2f 像素=%d"
            % (k, ratio, m["N_pred"], m["TP"], m["Pd"], n)
        )
