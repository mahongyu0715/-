"""对比固定 top-K 与自适应峰值筛选（高效版）。

优化点：每帧只计算一次候选（响应 + 连通域 + 峰值），6 个变体共享；
多进程并行；用查找表把选中的连通域还原成掩码。
600 帧预计 20 秒左右（原实现要 10 分钟以上）。

用法：
    python scripts/_archive/adaptive_test.py --frames 600
"""
from __future__ import annotations

import argparse
import glob
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from improved import local_normalize, mpcm_response, top_hat_response  # noqa: E402
from metrics import detection_metrics, target_level_match  # noqa: E402

VARIANTS = [
    ("固定 topk=10（当前）", "fixed", (10,)),
    ("固定 topk=20", "fixed", (20,)),
    ("自适应 alpha=0.5 maxk=50", "adaptive", (0.5, 50)),
    ("自适应 alpha=0.4 maxk=50", "adaptive", (0.4, 50)),
    ("自适应 alpha=0.6 maxk=50", "adaptive", (0.6, 50)),
    ("自适应 alpha=0.5 maxk=20", "adaptive", (0.5, 20)),
]


def _keep_fixed(cands, k):
    return [i for _, i in sorted(cands, key=lambda t: t[0], reverse=True)[:k]]


def _keep_adaptive(cands, alpha, maxk):
    if not cands:
        return []
    maxp = max(p for p, _ in cands)
    sel = sorted([(p, i) for p, i in cands if p >= alpha * maxp], key=lambda t: t[0], reverse=True)[:maxk]
    return [i for _, i in sel]


def eval_frame(task):
    img_path, mask_path = task
    im = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    mk = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if im is None or mk is None:
        return None
    gt = (mk > 0).astype(np.uint8) * 255
    resp = np.maximum(mpcm_response(im, scales=(2, 3, 5)), top_hat_response(im, 9))
    rn = local_normalize(resp, 31)
    binary = (rn > 3.0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cands = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if 1 <= area <= 200:
            cands.append((float(rn[labels == i].max()), i))

    out = {}
    for name, kind, params in VARIANTS:
        keep = _keep_fixed(cands, params[0]) if kind == "fixed" else _keep_adaptive(cands, params[0], params[1])
        lut = np.zeros(n, np.uint8)
        if keep:
            lut[np.asarray(keep, dtype=np.int32)] = 255
        det = lut[labels]
        px = detection_metrics(det, gt)
        tg = target_level_match(det, gt)
        out[name] = (tg["Pd"], px["Fa_1e-3"], px["F1"], len(keep), tg["N_gt"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT.parent / "data" / "IRDST_real"))
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    img_dir = Path(args.data) / "images" / "test"
    mask_dir = Path(args.data) / "masks" / "test"
    paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() == ".png")[: args.frames]
    tasks = [(str(p), str(mask_dir / p.name)) for p in paths]

    t0 = time.time()
    sums = {name: [0.0, 0.0, 0.0, 0, 0] for name, _, _ in VARIANTS}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(eval_frame, tasks, chunksize=16):
            if res is None:
                continue
            for name, vals in res.items():
                s = sums[name]
                s[0] += vals[0]
                s[1] += vals[1]
                s[2] += vals[2]
                s[3] += vals[3]
                s[4] += 1

    print(f"评估 {len(tasks)} 帧，用时 {time.time() - t0:.0f}s")
    for name, _, _ in VARIANTS:
        s = sums[name]
        cnt = s[4] or 1
        print(
            "%s: 目标级Pd=%.4f Fa=%.3f F1=%.4f 平均候选数=%.1f"
            % (name, s[0] / cnt, s[1] / cnt, s[2] / cnt, s[3] / cnt)
        )


if __name__ == "__main__":
    main()
