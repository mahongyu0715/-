r"""用 BasicIRSTD 预测掩码合成检测视频（红框=检测，绿色=GT）。

用法：
    python scripts/make_basicirstd_video.py --pred-dir "...\results\IRDST-real\RDIAN"
    python scripts/make_basicirstd_video.py --pred-dir ... --frames 3000 --fps 10
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
from imageio_ffmpeg import get_ffmpeg_exe

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent / "classic" / "src"))

from video import annotate_frame  # noqa: E402

IMG_EXTS = {".png", ".bmp", ".jpg", ".jpeg", ".tif"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--data", default=str(ROOT.parent / "data" / "IRDST_real"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "results" / "basicirstd_rdian" / "detection_3000.mp4"))
    ap.add_argument("--keep-frames", action="store_true")
    args = ap.parse_args()

    data = Path(args.data)
    img_dir = data / "images" / args.split
    mask_dir = data / "masks" / args.split
    pred_dir = Path(args.pred_dir)
    imgs = [p for p in sorted(img_dir.iterdir()) if p.suffix.lower() in IMG_EXTS][: args.frames]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = out.parent / "_frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True)

    t0 = time.time()
    print(f"渲染 {len(imgs)} 帧: {pred_dir}")
    written = 0
    for i, p in enumerate(imgs):
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        gt = cv2.imread(str(mask_dir / p.name), cv2.IMREAD_GRAYSCALE)
        det = cv2.imread(str(pred_dir / f"{args.split}_{p.stem}.png"), cv2.IMREAD_GRAYSCALE)
        vis = annotate_frame(
            im,
            det_mask=det,
            gt_mask=gt,
            index=written + 1,
        )
        cv2.imwrite(str(frames_dir / f"{written:05d}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        written += 1
        if (i + 1) % 500 == 0:
            print(f"  已渲染 {i + 1}/{len(imgs)} 帧, 用时 {time.time() - t0:.0f}s")

    ff = get_ffmpeg_exe()
    cmd = [
        ff, "-y", "-framerate", str(args.fps),
        "-i", str(frames_dir / "%05d.jpg"),
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p", str(out),
    ]
    print("调用 ffmpeg 编码...")
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        print(proc.stderr[-2000:])
        raise SystemExit(f"ffmpeg 失败: {proc.returncode}")
    if not args.keep_frames:
        shutil.rmtree(frames_dir)
    print(f"视频完成: {out} ({out.stat().st_size / 1e6:.1f} MB), 共 {written} 帧, 用时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
