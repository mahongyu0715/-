"""用 ffmpeg 合成 3000 帧检测视频（稳定方案：先存 jpg 序列，再 ffmpeg 编码）。

用法：
    python scripts/make_3000_video.py
    python scripts/make_3000_video.py --frames 3000 --fps 10
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from improved import detect_improved  # noqa: E402
from video import annotate_frame  # noqa: E402

IMG_EXTS = {".png", ".bmp", ".jpg", ".jpeg", ".tif"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT.parent / "data" / "IRDST_real"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--k", type=float, default=3.0)
    ap.add_argument("--win", type=int, default=31)
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--display-topk", type=int, default=5,
                    help="视频展示每帧最多显示的候选数（默认 5，仅影响视频，不影响指标）")
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--quantile", type=float, default=0.0)
    ap.add_argument("--out", default=str(ROOT / "results" / "improved_full" / "detection_3000.mp4"))
    ap.add_argument("--keep-frames", action="store_true", help="保留中间 jpg 序列")
    ap.add_argument("--resume", action="store_true",
                    help="断点续跑：保留已有 _frames 并跳过已渲染的帧")
    args = ap.parse_args()

    data = Path(args.data)
    img_dir = data / "images" / args.split
    mask_dir = data / "masks" / args.split
    paths = [p for p in sorted(img_dir.iterdir()) if p.suffix.lower() in IMG_EXTS]
    paths = paths[: args.frames]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = out.parent / "_frames"
    resume = args.resume and frames_dir.exists() and any(frames_dir.glob('*.jpg'))
    if resume:
        done = len(list(frames_dir.glob('*.jpg')))
        print(f"断点续跑：已存在 {done} 帧，将跳过", flush=True)
    else:
        if frames_dir.exists():
            shutil.rmtree(frames_dir)
        frames_dir.mkdir(parents=True)

    t0 = time.time()
    print(f"生成 {len(paths)} 帧检测结果: k={args.k} win={args.win} topk={args.topk} "
          f"alpha={args.alpha} display_topk={args.display_topk}", flush=True)
    skipped = 0
    for i, p in enumerate(paths):
        target = frames_dir / f"{i:05d}.jpg"
        if resume and target.exists():
            skipped += 1
            continue
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        mk = cv2.imread(str(mask_dir / p.name), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        gt = (mk > 0).astype(np.uint8) * 255 if mk is not None else None
        det = detect_improved(im, k=args.k, win=args.win, topk=args.display_topk, alpha=args.alpha, quantile=args.quantile)
        vis = annotate_frame(im, det_mask=det, gt_mask=gt, index=i + 1)
        cv2.imwrite(str(target), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if (i + 1) % 200 == 0:
            done = i + 1
            elapsed = time.time() - t0
            speed = done / max(elapsed, 1e-6)
            eta = (len(paths) - done) / max(speed, 1e-6)
            print(f"  已渲染 {done}/{len(paths)} 帧（{done / len(paths) * 100:.0f}%），"
                  f"用时 {elapsed:.0f}s，剩余约 {eta:.0f}s", flush=True)

    total_frames = len(list(frames_dir.glob('*.jpg')))
    print(f"渲染完毕：共 {total_frames} 帧（跳过已存在 {skipped} 帧），用时 {time.time() - t0:.0f}s", flush=True)

    ff = get_ffmpeg_exe()
    cmd = [
        ff,
        "-y",
        "-framerate",
        str(args.fps),
        "-i",
        str(frames_dir / "%05d.jpg"),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        str(out),
    ]
    print("调用 ffmpeg 编码...", flush=True)
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        print(proc.stderr[-2000:])
        raise SystemExit(f"ffmpeg 失败: {proc.returncode}")

    if not args.keep_frames:
        shutil.rmtree(frames_dir)
    size_mb = out.stat().st_size / 1e6
    print(f"视频完成: {out} ({size_mb:.1f} MB), 总用时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
