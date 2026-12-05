"""改进算法 vs 基线的对比评估（IRDST test 子集）。

用法：
    python scripts/eval_improved.py --frames 600
    python scripts/eval_improved.py --frames 8130 --no-video   # 全量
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

from algorithms import detect_mpcm, detect_top_hat  # noqa: E402
from improved import detect_improved  # noqa: E402
from metrics import detection_metrics, target_level_match  # noqa: E402
from video import make_video  # noqa: E402

IMG_EXTS = {".png", ".bmp", ".jpg", ".jpeg", ".tif"}


def load_data(base: Path, split: str, n: int) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    img_dir = base / "images" / split
    if not img_dir.exists():
        img_dir = base / "images"
    paths = [p for p in sorted(img_dir.iterdir()) if p.suffix.lower() in IMG_EXTS]
    if n > 0:
        paths = paths[:n]
    imgs, gts, names = [], [], []
    for p in paths:
        data_root = p.parent.parent.parent
        mask_dir = data_root / "masks" / split if (data_root / "masks" / split).exists() else data_root / "masks"
        mask = mask_dir / p.name
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        mk = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
        if im is None or mk is None:
            continue
        if mk.shape != im.shape:
            mk = cv2.resize(mk, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
        imgs.append(im)
        gts.append((mk > 0).astype(np.uint8) * 255)
        names.append(p.name)
    return imgs, gts, names


def evaluate(name: str, fn, imgs, gts) -> dict:
    px, tg = [], []
    for im, g in zip(imgs, gts):
        d = fn(im)
        px.append(detection_metrics(d, g))
        tg.append(target_level_match(d, g))
    row = {
        "method": name,
        "frames": len(imgs),
        "Pd_pixel": float(np.mean([m["Pd"] for m in px])),
        "Fa_1e-3": float(np.mean([m["Fa_1e-3"] for m in px])),
        "F1_pixel": float(np.mean([m["F1"] for m in px])),
        "Pd_target": float(np.mean([m["Pd"] for m in tg])),
    }
    print(f"  {name:18s}: 像素Pd={row['Pd_pixel']:.4f} Fa×1e-3={row['Fa_1e-3']:.3f} "
          f"F1={row['F1_pixel']:.4f} | 目标级Pd={row['Pd_target']:.4f}")
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT.parent / "data" / "IRDST_real"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--frames", type=int, default=600, help="0=全部")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "compare"))
    args = ap.parse_args()

    imgs, gts, names = load_data(Path(args.data), args.split, args.frames)
    print(f"数据: {len(imgs)} 帧")

    base_k, base_ratio = 4.5, 0.002
    methods = [
        ("tophat", lambda im: detect_top_hat(im, se_size=5, k=base_k, max_ratio=base_ratio)),
        ("mpcm", lambda im: detect_mpcm(im, scales=(1, 2, 3, 5), k=base_k, max_ratio=base_ratio)),
        ("improved_final", lambda im: detect_improved(im, k=3.0, win=31, topk=50, alpha=0.6)),
        ("improved_pure_k4.0", lambda im: detect_improved(im, k=4.0, win=31, topk=1000, alpha=0.0)),
    ]
    rows = [evaluate(name, fn, imgs, gts) for name, fn in methods]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "compare_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"指标已写入: {csv_path}")

    if not args.no_video:
        fn_best = methods[2][1]
        dets = [fn_best(im) for im in imgs[:400]]
        make_video(imgs[:400], out_dir / "improved_demo.mp4", det_masks=dets, gt_masks=gts[:400], fps=10)
        print("对比视频: results/compare/improved_demo.mp4")


if __name__ == "__main__":
    main()
