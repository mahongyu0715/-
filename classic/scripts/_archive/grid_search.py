"""系统性参数搜索：在 600 帧上扫描影响检测质量的关键参数。

扫描维度：
- 开运算核：3（当前）vs 0（不做，避免小目标被侵蚀）
- 自动阈值分位：0.10% / 0.15% / 0.20% / 0.25% / 0.30%
- 自适应筛选 alpha：0.5 / 0.6 / 0.7

用法：
    python scripts/_archive/grid_search.py --frames 600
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

OPEN_KERNELS = (3, 0)
QUANTILES = (0.0010, 0.0015, 0.0020, 0.0025, 0.0030)
ALPHAS = (0.5, 0.6, 0.7)


def eval_frame(task):
    img_path, mask_path = task
    im = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    mk = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if im is None or mk is None:
        return None
    gt = (mk > 0).astype(np.uint8) * 255
    # 响应只算一次：多尺度 MPCM（含 scale=1 覆盖更小目标）+ Top-hat 融合
    resp = np.maximum(mpcm_response(im, scales=(1, 2, 3, 5)), top_hat_response(im, 9))
    rn = local_normalize(resp, 31)

    out = {}
    for ok in OPEN_KERNELS:
        for q in QUANTILES:
            th = float(np.quantile(rn, 1.0 - q))
            mask = (rn > th).astype(np.uint8) * 255
            for a in ALPHAS:
                det = postprocess(mask, rn, topk=50, area_max=200, alpha=a, open_kernel=ok)
                px = detection_metrics(det, gt)
                tg = target_level_match(det, gt)
                out[(ok, q, a)] = (tg["Pd"], px["Fa_1e-3"], px["F1"], tg["TP"], tg["N_gt"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    img_dir = ROOT.parent / "data" / "IRDST_real" / "images" / "test"
    mask_dir = ROOT.parent / "data" / "IRDST_real" / "masks" / "test"
    paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() == ".png")[: args.frames]
    tasks = [(str(p), str(mask_dir / p.name)) for p in paths]

    keys = [(ok, q, a) for ok in OPEN_KERNELS for q in QUANTILES for a in ALPHAS]
    sums = {k: [0.0, 0.0, 0.0, 0, 0] for k in keys}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(eval_frame, tasks, chunksize=8):
            if res is None:
                continue
            for k, v in res.items():
                s = sums[k]
                s[0] += v[0]
                s[1] += v[1]
                s[2] += v[2]
                s[3] += v[3]
                s[4] += v[4]

    print(f"网格搜索：{len(tasks)} 帧 × {len(keys)} 配置，用时 {time.time() - t0:.0f}s\n")
    print("按目标级Pd排序（前 15）：")
    rows = []
    for k in keys:
        s = sums[k]
        n = len(tasks) or 1
        rows.append((k, s[0] / n, s[1] / n, s[2] / n, s[3], s[4]))
    rows.sort(key=lambda r: r[1], reverse=True)
    for (ok, q, a), pd, fa, f1, tp, ngt in rows[:15]:
        print(
            "  open=%d q=%.2f%% alpha=%.1f: Pd=%.4f Fa=%.3f F1=%.4f (命中 %d/%d)"
            % (ok, q * 100, a, pd, fa, f1, tp, ngt)
        )


if __name__ == "__main__":
    main()
