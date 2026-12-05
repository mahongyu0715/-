"""改进算法 V2 参数扫描（IRDST test 子集）。

用法：
    python scripts/_archive/tune_v2.py --frames 150
扫描 k / win / topk，输出目标级 Pd 与像素级 Fa。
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

from improved import detect_improved  # noqa: E402
from metrics import detection_metrics, target_level_match  # noqa: E402


def load_data(base: Path, n: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    img_dir = base / "images" / "test"
    paths = sorted(glob.glob(str(img_dir / "*.png")))[:n]
    imgs, gts = [], []
    for p in paths:
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        mk = cv2.imread(p.replace("images", "masks"), cv2.IMREAD_GRAYSCALE)
        if im is None or mk is None:
            continue
        imgs.append(im)
        gts.append((mk > 0).astype(np.uint8) * 255)
    return imgs, gts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT.parent / "data" / "IRDST_real"))
    ap.add_argument("--frames", type=int, default=150)
    args = ap.parse_args()

    imgs, gts = load_data(Path(args.data), args.frames)
    print(f"参数扫描: {len(imgs)} 帧")

    best = None
    for k in (3.0, 3.5, 4.0):
        for win in (21, 31):
            for topk in (10, 30, 60):
                pds, fas, f1s = [], [], []
                for im, g in zip(imgs, gts):
                    d = detect_improved(im, k=k, win=win, topk=topk)
                    tg = target_level_match(d, g)
                    px = detection_metrics(d, g)
                    pds.append(tg["Pd"])
                    fas.append(px["Fa_1e-3"])
                    f1s.append(px["F1"])
                pd, fa, f1 = float(np.mean(pds)), float(np.mean(fas)), float(np.mean(f1s))
                print(f"  k={k:.1f} win={win} topk={topk:2d}: 目标级Pd={pd:.3f} Fa×1e-3={fa:.2f} F1={f1:.3f}")
                score = pd - 0.02 * fa
                if best is None or score > best[0]:
                    best = (score, k, win, topk, pd, fa, f1)

    print("\n最优参数:")
    print(f"  k={best[1]} win={best[2]} topk={best[3]} -> 目标级Pd={best[4]:.3f} Fa×1e-3={best[5]:.2f} F1={best[6]:.3f}")


if __name__ == "__main__":
    main()
