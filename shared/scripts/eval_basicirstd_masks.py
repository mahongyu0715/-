r"""用统一口径评估 BasicIRSTD 保存的预测掩码（默认 RDIAN / IRDST test）。

预测掩码由 BasicIRSTD 的 test.py 保存为 results/<dataset>/<model>/test_<stem>.png
（IRDST 的帧名带 "test/" 前缀，保存时已替换为 "test_"）。

用法：
    python scripts/eval_basicirstd_masks.py --pred-dir "...\results\IRDST-real\RDIAN"
    python scripts/eval_basicirstd_masks.py --pred-dir ... --frames 3000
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
sys.path.insert(0, str(ROOT.parent / "classic" / "src"))

from metrics import detection_metrics, target_level_match  # noqa: E402

IMG_EXTS = {".png", ".bmp", ".jpg", ".jpeg", ".tif"}


def _eval_one(task: tuple[str, str, float]) -> dict | None:
    pred_path, gt_path, match_dist = task
    pred = cv2.imread(pred_path, cv2.IMREAD_GRAYSCALE)
    gt = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    if pred is None or gt is None:
        return None
    pred = (pred > 0).astype(np.uint8) * 255
    gt = (gt > 0).astype(np.uint8) * 255
    px = detection_metrics(pred, gt)
    tg = target_level_match(pred, gt, match_dist=match_dist)
    return {
        "frame": Path(gt_path).name,
        "Pd_pixel": px["Pd"],
        "Fa_1e-3": px["Fa_1e-3"],
        "F1": px["F1"],
        "Pd_target": tg["Pd"],
        "F1_target": tg["F1"],
        "N_pred": tg["N_pred"],
        "N_gt": tg["N_gt"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True, help="RDIAN 预测掩码目录")
    ap.add_argument("--data", default=str(ROOT.parent / "data" / "IRDST_real"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--match-dist", type=float, default=4.0)
    ap.add_argument("--method", default="RDIAN")
    ap.add_argument("--out", default=str(ROOT / "results" / "basicirstd_rdian"))
    args = ap.parse_args()

    data = Path(args.data)
    mask_dir = data / "masks" / args.split
    pred_dir = Path(args.pred_dir)
    gts = [p for p in sorted(mask_dir.iterdir()) if p.suffix.lower() in IMG_EXTS]
    if args.frames > 0:
        gts = gts[: args.frames]

    tasks = []
    missing = 0
    for gt in gts:
        pred = pred_dir / f"{args.split}_{gt.stem}.png"
        if not pred.exists():
            missing += 1
            continue
        tasks.append((str(pred), str(gt), args.match_dist))
    if missing:
        print(f"警告: {missing} 帧缺少预测掩码，已跳过")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"评估 {len(tasks)} 帧, workers={args.workers}, match_dist={args.match_dist}")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(_eval_one, tasks, chunksize=64)):
            if r is not None:
                rows.append(r)
            if (i + 1) % 2000 == 0:
                print(f"  已处理 {i + 1}/{len(tasks)} 帧, 用时 {time.time() - t0:.0f}s")
    if not rows:
        raise SystemExit("没有可评估的预测掩码")

    summary = {
        "method": args.method,
        "frames": len(rows),
        "Pd_pixel": float(np.mean([r["Pd_pixel"] for r in rows])),
        "Fa_1e-3": float(np.mean([r["Fa_1e-3"] for r in rows])),
        "F1": float(np.mean([r["F1"] for r in rows])),
        "Pd_target": float(np.mean([r["Pd_target"] for r in rows])),
        "F1_target": float(np.mean([r["F1_target"] for r in rows])),
        "N_pred": int(sum(r["N_pred"] for r in rows)),
        "N_gt": int(sum(r["N_gt"] for r in rows)),
    }
    print(
        f"{args.method}: 像素Pd={summary['Pd_pixel']:.4f} Fa×1e-3={summary['Fa_1e-3']:.3f} "
        f"F1={summary['F1']:.4f} | 目标级Pd={summary['Pd_target']:.4f} F1={summary['F1_target']:.4f} "
        f"({time.time() - t0:.0f}s)"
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
