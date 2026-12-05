"""全量 IRDST test 上跑改进算法：流式输出指标 CSV + 前 N 帧检测视频。

用法：
    python scripts/_archive/run_improved_full.py
    python scripts/_archive/run_improved_full.py --frames 2000 --video-frames 1000   # 快速验证
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from improved import detect_improved  # noqa: E402
from metrics import detection_metrics, target_level_match  # noqa: E402
from video import annotate_frame  # noqa: E402

IMG_EXTS = {".png", ".bmp", ".jpg", ".jpeg", ".tif"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT.parent / "data" / "IRDST_real"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--frames", type=int, default=0, help="0=全部")
    ap.add_argument("--video-frames", type=int, default=3000, help="视频帧数（题目要求 ≥3000）")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--k", type=float, default=3.0)
    ap.add_argument("--win", type=int, default=31)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "results" / "improved_full"))
    args = ap.parse_args()

    data = Path(args.data)
    img_dir = data / "images" / args.split
    mask_dir = data / "masks" / args.split
    paths = [p for p in sorted(img_dir.iterdir()) if p.suffix.lower() in IMG_EXTS]
    if args.frames > 0:
        paths = paths[: args.frames]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / f"detection_{min(len(paths), args.video_frames)}.mp4"

    writer = None
    rows = []
    t0 = time.time()
    print(
        f"改进算法全量: {len(paths)} 帧, k={args.k} win={args.win} topk={args.topk}, "
        f"视频前 {min(len(paths), args.video_frames)} 帧"
    )

    for i, p in enumerate(paths):
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        mk = cv2.imread(str(mask_dir / p.name), cv2.IMREAD_GRAYSCALE)
        if im is None or mk is None:
            continue
        gt = (mk > 0).astype(np.uint8) * 255
        det = detect_improved(im, k=args.k, win=args.win, topk=args.topk)
        px = detection_metrics(det, gt)
        tg = target_level_match(det, gt)
        rows.append(
            {
                "frame": p.name,
                "Pd_pixel": px["Pd"],
                "Fa_1e-3": px["Fa_1e-3"],
                "F1": px["F1"],
                "Pd_target": tg["Pd"],
                "N_pred": tg["N_pred"],
            }
        )

        if i < args.video_frames:
            if writer is None:
                h, w = im.shape
                writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), float(args.fps), (w, h))
            vis = annotate_frame(im, det_mask=det, gt_mask=gt, index=i + 1)
            writer.write(vis)

        if (i + 1) % 1000 == 0:
            print(f"  已处理 {i + 1}/{len(paths)} 帧, 用时 {time.time() - t0:.0f}s")

    if writer is not None:
        writer.release()
        print(f"视频已写入: {video_path}")

    summary = {
        "method": "improved",
        "k": args.k,
        "win": args.win,
        "topk": args.topk,
        "frames": len(rows),
        "Pd_pixel": float(np.mean([r["Pd_pixel"] for r in rows])),
        "Fa_1e-3": float(np.mean([r["Fa_1e-3"] for r in rows])),
        "F1": float(np.mean([r["F1"] for r in rows])),
        "Pd_target": float(np.mean([r["Pd_target"] for r in rows])),
    }
    print(
        f"全量结果: 像素Pd={summary['Pd_pixel']:.4f} Fa×1e-3={summary['Fa_1e-3']:.3f} "
        f"F1={summary['F1']:.4f} | 目标级Pd={summary['Pd_target']:.4f}"
    )

    with (out_dir / "per_frame_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer_csv = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer_csv.writeheader()
        writer_csv.writerows(rows)
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer_csv = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer_csv.writeheader()
        writer_csv.writerow(summary)
    print(f"指标已写入: {out_dir}")


if __name__ == "__main__":
    main()
