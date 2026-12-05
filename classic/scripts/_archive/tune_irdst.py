"""在 IRDST_real 测试集上扫描 Top-hat / MPCM 的关键参数。

用法：
    python scripts/_archive/tune_irdst.py --frames 120
输出：每组 (se_size, k) 的目标级 Pd 与像素级 Fa，用于选基线参数。
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from algorithms import adaptive_threshold, mpcm_saliency, top_hat_response  # noqa: E402
from metrics import detection_metrics, target_level_match  # noqa: E402


def load_data(base: Path, n: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    img_paths = sorted(glob.glob(str(base / "images" / "test" / "*.png")))[:n]
    imgs, gts = [], []
    for p in img_paths:
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        mp = p.replace("images", "masks")
        mk = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if im is None or mk is None:
            continue
        imgs.append(im)
        gts.append((mk > 0).astype(np.uint8) * 255)
    return imgs, gts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT.parent / "data" / "IRDST_real"))
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--ratio", type=float, default=0.002)
    args = ap.parse_args()

    imgs, gts = load_data(Path(args.data), args.frames)
    print(f"参数扫描: {len(imgs)} 帧, ratio={args.ratio}")

    print("\n=== Top-hat (se_size × k) ===")
    for se in (5, 7, 9, 11):
        for k in (3.0, 3.5, 4.0, 4.5, 5.0):
            pds, fas = [], []
            for im, g in zip(imgs, gts):
                d = adaptive_threshold(top_hat_response(im, se_size=se), k=k, max_ratio=args.ratio)
                pds.append(target_level_match(d, g)["Pd"])
                fas.append(detection_metrics(d, g)["Fa_1e-3"])
            print(f"  se={se:2d} k={k:.1f}: 目标级Pd={np.mean(pds):.3f}  Fa×1e-3={np.mean(fas):.2f}")

    print("\n=== MPCM (k) ===")
    for k in (3.0, 3.5, 4.0, 4.5, 5.0):
        pds, fas = [], []
        for im, g in zip(imgs, gts):
            d = adaptive_threshold(mpcm_saliency(im, scales=(3, 5, 7)), k=k, max_ratio=args.ratio)
            pds.append(target_level_match(d, g)["Pd"])
            fas.append(detection_metrics(d, g)["Fa_1e-3"])
        print(f"  k={k:.1f}: 目标级Pd={np.mean(pds):.3f}  Fa×1e-3={np.mean(fas):.2f}")


if __name__ == "__main__":
    main()
