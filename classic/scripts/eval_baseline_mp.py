"""基线（Top-hat / MPCM）多进程全量评估。

用法：
    python scripts/eval_baseline_mp.py                    # 全量 test，k=4.5
    python scripts/eval_baseline_mp.py --frames 600
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from algorithms import detect_mpcm, detect_top_hat  # noqa: E402
from metrics import detection_metrics, target_level_match  # noqa: E402

IMG_EXTS = {".png", ".bmp", ".jpg", ".jpeg", ".tif"}


def _eval_one(task: tuple[str, str, str, float, float]) -> dict | None:
    img_path, mask_path, method, k, ratio = task
    im = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    mk = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if im is None or mk is None:
        return None
    gt = (mk > 0).astype(np.uint8) * 255
    if method == "tophat":
        det = detect_top_hat(im, se_size=9, k=k, max_ratio=ratio)
    else:
        det = detect_mpcm(im, scales=(1, 2, 3, 5), k=k, max_ratio=ratio)
    px = detection_metrics(det, gt)
    tg = target_level_match(det, gt)
    return {
        "method": method,
        "Pd_pixel": px["Pd"],
        "Fa_1e-3": px["Fa_1e-3"],
        "F1": px["F1"],
        "Pd_target": tg["Pd"],
        "F1_target": tg["F1"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT.parent / "data" / "IRDST_real"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--k", type=float, default=4.5)
    ap.add_argument("--ratio", type=float, default=0.002)
    ap.add_argument("--out", default=str(ROOT / "results" / "IRDST_real_test"))
    args = ap.parse_args()

    data = Path(args.data)
    img_dir = data / "images" / args.split
    mask_dir = data / "masks" / args.split
    paths = [p for p in sorted(img_dir.iterdir()) if p.suffix.lower() in IMG_EXTS]
    if args.frames > 0:
        paths = paths[: args.frames]

    tasks = []
    for method in ("tophat", "mpcm"):
        tasks += [(str(p), str(mask_dir / p.name), method, args.k, args.ratio) for p in paths]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"基线多进程评估: {len(paths)} 帧 x 2 方法, workers={args.workers}, k={args.k}, ratio={args.ratio}")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(_eval_one, tasks, chunksize=32)):
            if r is not None:
                rows.append(r)
            if (i + 1) % 4000 == 0:
                print(f"  已处理 {i + 1}/{len(tasks)}, 用时 {time.time() - t0:.0f}s")

    summary = []
    for method in ("tophat", "mpcm"):
        sub = [r for r in rows if r["method"] == method]
        summary.append({
            "dataset": data.name,
            "split": args.split,
            "method": method,
            "frames": len(sub),
            "k": args.k,
            "Pd_pixel": float(np.mean([r["Pd_pixel"] for r in sub])),
            "Fa_1e-3": float(np.mean([r["Fa_1e-3"] for r in sub])),
            "F1_pixel": float(np.mean([r["F1"] for r in sub])),
            "Pd_target": float(np.mean([r["Pd_target"] for r in sub])),
            "F1_target": float(np.mean([r["F1_target"] for r in sub])),
        })
        s = summary[-1]
        print(f"  {method:6s} 像素Pd={s['Pd_pixel']:.4f} Fa×1e-3={s['Fa_1e-3']:.4f} "
              f"F1={s['F1_pixel']:.4f} 目标级Pd={s['Pd_target']:.4f}")

    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    print(f"耗时 {time.time() - t0:.0f}s，结果写入 {out_dir}")


if __name__ == "__main__":
    main()
