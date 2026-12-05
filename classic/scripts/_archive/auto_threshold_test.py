"""验证自适应阈值方案：Otsu 与分位数阈值（对比手动 k）。

用法：
    python scripts/_archive/auto_threshold_test.py --frames 600
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from improved import local_normalize, mpcm_response, postprocess, top_hat_response  # noqa: E402
from metrics import detection_metrics, target_level_match  # noqa: E402

VARIANTS = [
    ("Otsu + alpha0.6", "otsu", 0.0),
    ("分位数0.05% + alpha0.6", "quantile", 0.0005),
    ("分位数0.1% + alpha0.6", "quantile", 0.001),
    ("分位数0.2% + alpha0.6", "quantile", 0.002),
]


def eval_frame(task):
    img_path, mask_path, mode, param = task
    im = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    mk = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if im is None or mk is None:
        return None
    gt = (mk > 0).astype(np.uint8) * 255
    resp = np.maximum(mpcm_response(im, scales=(2, 3, 5)), top_hat_response(im, 9))
    rn = local_normalize(resp, 31)

    if mode == "otsu":
        u8 = cv2.normalize(rn, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        th, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = (u8 > th).astype(np.uint8) * 255
    else:
        th = float(np.quantile(rn, 1.0 - param))
        binary = (rn > th).astype(np.uint8) * 255

    det = postprocess(binary, rn, topk=50, area_max=200, alpha=0.6)
    px = detection_metrics(det, gt)
    tg = target_level_match(det, gt)
    return (tg["Pd"], px["Fa_1e-3"], px["F1"], tg["TP"], tg["N_gt"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    img_dir = ROOT.parent / "data" / "IRDST_real" / "images" / "test"
    mask_dir = ROOT.parent / "data" / "IRDST_real" / "masks" / "test"
    paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() == ".png")[: args.frames]

    for name, mode, param in VARIANTS:
        tasks = [(str(p), str(mask_dir / p.name), mode, param) for p in paths]
        t0 = time.time()
        acc = [0.0, 0.0, 0.0, 0, 0]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(eval_frame, tasks, chunksize=16):
                if r is None:
                    continue
                acc[0] += r[0]
                acc[1] += r[1]
                acc[2] += r[2]
                acc[3] += r[3]
                acc[4] += r[4]
        n = len(tasks) or 1
        print(
            "%s: 目标级Pd=%.4f Fa=%.3f F1=%.4f 命中=%d/%d 用时%.0fs"
            % (name, acc[0] / n, acc[1] / n, acc[2] / n, acc[3], acc[4], time.time() - t0)
        )


if __name__ == "__main__":
    main()
