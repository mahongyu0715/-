"""消融实验：验证改进算法各组件贡献（IRDST test 子集）。

变体：
  A. MPCM 响应 + 全局阈值
  B. MPCM 响应 + 局部归一化 + 阈值
  C. MPCM + Top-hat 融合 + 局部归一化 + 阈值
  D. 完整改进（C + 自适应候选筛选）

用法：
    python scripts/ablation.py --frames 600
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from improved import (  # noqa: E402
    detect_improved,
    local_normalize,
    mpcm_response,
    top_hat_response,
)
from metrics import detection_metrics, target_level_match  # noqa: E402


def global_threshold(resp: np.ndarray, k: float) -> np.ndarray:
    th = float(resp.mean()) + k * float(resp.std())
    return (resp > th).astype(np.uint8) * 255


def variant_a(im: np.ndarray) -> np.ndarray:
    return global_threshold(mpcm_response(im, scales=(1, 2, 3, 5)), 7.5)


def variant_b(im: np.ndarray) -> np.ndarray:
    return global_threshold(local_normalize(mpcm_response(im, scales=(1, 2, 3, 5)), 31), 7.5)


def variant_c(im: np.ndarray) -> np.ndarray:
    resp = np.maximum(mpcm_response(im, scales=(1, 2, 3, 5)), top_hat_response(im, 9))
    return global_threshold(local_normalize(resp, 31), 5.5)


def variant_d(im: np.ndarray) -> np.ndarray:
    return detect_improved(im, k=3.0, win=31, topk=50, alpha=0.6)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT.parent / "data" / "IRDST_real"))
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--out", default=str(ROOT / "results" / "ablation"))
    args = ap.parse_args()

    data = Path(args.data)
    paths = sorted(glob.glob(str(data / "images" / "test" / "*.png")))[: args.frames]
    imgs, gts = [], []
    for p in paths:
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        mk = cv2.imread(p.replace("images", "masks"), cv2.IMREAD_GRAYSCALE)
        if im is None or mk is None:
            continue
        imgs.append(im)
        gts.append((mk > 0).astype(np.uint8) * 255)
    print(f"消融实验: {len(imgs)} 帧")

    variants = [
        ("A_MPCM_global", variant_a),
        ("B_MPCM_norm", variant_b),
        ("C_fuse_norm", variant_c),
        ("D_full", variant_d),
    ]
    rows = []
    for name, fn in variants:
        pds, fas, f1s = [], [], []
        for im, g in zip(imgs, gts):
            d = fn(im)
            tg = target_level_match(d, g)
            px = detection_metrics(d, g)
            pds.append(tg["Pd"])
            fas.append(px["Fa_1e-3"])
            f1s.append(px["F1"])
        row = {
            "variant": name,
            "frames": len(imgs),
            "Pd_target": float(np.mean(pds)),
            "Fa_1e-3": float(np.mean(fas)),
            "F1": float(np.mean(f1s)),
        }
        rows.append(row)
        print(f"  {name:16s}: 目标级Pd={row['Pd_target']:.4f} Fa×1e-3={row['Fa_1e-3']:.3f} F1={row['F1']:.4f}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "ablation_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"消融结果已写入: {out / 'ablation_metrics.csv'}")


if __name__ == "__main__":
    main()
