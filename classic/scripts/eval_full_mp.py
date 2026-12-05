"""全量 IRDST test 改进算法指标（多进程加速）。

用法：
    python scripts/eval_full_mp.py
    python scripts/eval_full_mp.py --frames 2000 --workers 6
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

from improved import detect_improved  # noqa: E402
from metrics import detection_metrics, target_level_match  # noqa: E402

IMG_EXTS = {".png", ".bmp", ".jpg", ".jpeg", ".tif"}


def _eval_one(task: tuple[str, str, float, int, int, float, float]) -> dict | None:
    img_path, mask_path, k, win, topk, alpha, quantile = task
    im = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    mk = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if im is None or mk is None:
        return None
    gt = (mk > 0).astype(np.uint8) * 255
    det = detect_improved(im, k=k, win=win, topk=topk, alpha=alpha, quantile=quantile)
    px = detection_metrics(det, gt)
    tg = target_level_match(det, gt)
    return {
        "frame": Path(img_path).name,
        "Pd_pixel": px["Pd"],
        "Fa_1e-3": px["Fa_1e-3"],
        "F1": px["F1"],
        "Pd_target": tg["Pd"],
        "F1_target": tg["F1"],
        "N_pred": tg["N_pred"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT.parent / "data" / "IRDST_real"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--k", type=float, default=3.0)
    ap.add_argument("--win", type=int, default=31)
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--quantile", type=float, default=0.0)
    ap.add_argument("--out", default=str(ROOT / "results" / "improved_full"))
    args = ap.parse_args()

    data = Path(args.data)
    img_dir = data / "images" / args.split
    mask_dir = data / "masks" / args.split
    paths = [p for p in sorted(img_dir.iterdir()) if p.suffix.lower() in IMG_EXTS]
    if args.frames > 0:
        paths = paths[: args.frames]
    tasks = [(str(p), str(mask_dir / p.name), args.k, args.win, args.topk, args.alpha, args.quantile) for p in paths]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"多进程评估: {len(tasks)} 帧, workers={args.workers}, k={args.k} win={args.win} topk={args.topk} alpha={args.alpha} quantile={args.quantile}")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(_eval_one, tasks, chunksize=32)):
            if r is not None:
                rows.append(r)
            if (i + 1) % 2000 == 0:
                print(f"  已处理 {i + 1}/{len(tasks)} 帧, 用时 {time.time() - t0:.0f}s")

    summary = {
        "method": "improved",
        "k": args.k,
        "win": args.win,
        "topk": args.topk,
        "alpha": args.alpha,
        "quantile": args.quantile,
        "frames": len(rows),
        "Pd_pixel": float(np.mean([r["Pd_pixel"] for r in rows])),
        "Fa_1e-3": float(np.mean([r["Fa_1e-3"] for r in rows])),
        "F1": float(np.mean([r["F1"] for r in rows])),
        "Pd_target": float(np.mean([r["Pd_target"] for r in rows])),
        "F1_target": float(np.mean([r["F1_target"] for r in rows])),
    }
    print(
        f"全量结果: 像素Pd={summary['Pd_pixel']:.4f} Fa×1e-3={summary['Fa_1e-3']:.3f} "
        f"F1={summary['F1']:.4f} | 目标级Pd={summary['Pd_target']:.4f} 目标级F1={summary['F1_target']:.4f}  ({time.time() - t0:.0f}s)"
    )

    with (out_dir / "per_frame_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)
    print(f"指标已写入: {out_dir}")


if __name__ == "__main__":
    main()
