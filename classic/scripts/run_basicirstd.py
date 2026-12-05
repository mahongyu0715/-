"""在 BasicIRSTD 格式数据集上跑传统基线（Top-hat / MPCM）。

目录约定（与 BasicIRSTD 一致）：
    <dataset>/
      images/<idx>.png      # 或 .bmp
      masks/<idx>.png
      img_idx/train_<name>.txt
      img_idx/test_<name>.txt

用法（在 classic 目录下运行）：
    python scripts/run_basicirstd.py --dataset-dir ../data/IRSTD-1K --split test
    python scripts/run_basicirstd.py --dataset-dir ../data/IRDST_real --split test --max-frames 300
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from algorithms import detect_mpcm, detect_top_hat  # noqa: E402
from metrics import detection_metrics, target_level_match  # noqa: E402
from video import make_video  # noqa: E402


def read_idx_list(idx_dir: Path, split: str) -> list[str]:
    files = sorted(idx_dir.glob(f"{split}_*.txt")) or sorted(idx_dir.glob(f"{split}.txt"))
    if not files:
        raise SystemExit(f"找不到 {split} 索引: {idx_dir}")
    lines = [ln.strip() for ln in files[0].read_text(encoding="utf-8", errors="ignore").splitlines()]
    return [ln for ln in lines if ln]


def locate(base: Path, folder: str, name: str, split: str | None = None) -> Path | None:
    for ext in (".png", ".bmp", ".jpg", ".jpeg", ".tif"):
        candidates: list[Path] = []
        if split:
            candidates.append(base / folder / split / (name + ext))
        candidates.append(base / folder / (name + ext))
        for cand in candidates:
            if cand.exists():
                return cand
    return None


def load_pair(base: Path, name: str, split: str) -> tuple[np.ndarray, np.ndarray] | None:
    ip = locate(base, "images", name, split)
    mp = locate(base, "masks", name, split)
    if ip is None or mp is None:
        return None
    img = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
    if img is None or mask is None:
        return None
    if mask.shape != img.shape:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    return img, ((mask > 0).astype(np.uint8) * 255)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-dir", required=True, help="数据集根目录（含 images/masks/img_idx）")
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--max-frames", type=int, default=0, help="最多处理帧数，0=全部")
    ap.add_argument("--method", default="both", choices=["tophat", "mpcm", "both"])
    ap.add_argument("--k", type=float, default=4.5)
    ap.add_argument("--ratio", type=float, default=0.002)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--video-max", type=int, default=400, help="视频最多用多少帧")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    data_dir = Path(args.dataset_dir)
    name_tag = data_dir.name
    idx_dir = data_dir / "img_idx"
    if idx_dir.exists():
        names = read_idx_list(idx_dir, args.split)
    else:
        # 兼容 IRDST_real 这类 images/<split>/ 平铺结构
        img_dir = data_dir / "images" / args.split
        if not img_dir.exists():
            img_dir = data_dir / "images"
        exts = {".png", ".bmp", ".jpg", ".jpeg", ".tif"}
        names = [p.stem for p in sorted(img_dir.iterdir()) if p.suffix.lower() in exts]
    if args.max_frames > 0:
        names = names[: args.max_frames]

    methods = []
    if args.method in ("tophat", "both"):
        methods.append(("tophat", lambda im: detect_top_hat(im, se_size=9, k=args.k, max_ratio=args.ratio)))
    if args.method in ("mpcm", "both"):
        methods.append(("mpcm", lambda im: detect_mpcm(im, scales=(1, 2, 3, 5), k=args.k, max_ratio=args.ratio)))

    out_dir = Path(args.out) / f"{name_tag}_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"数据集: {name_tag}  split={args.split}  帧数={len(names)}")
    frames_all: list[np.ndarray] = []
    gts_all: list[np.ndarray] = []
    for n in names:
        pair = load_pair(data_dir, n, args.split)
        if pair is not None:
            frames_all.append(pair[0])
            gts_all.append(pair[1])
    print(f"成功读取 {len(frames_all)} 帧")

    rows = []
    for mname, fn in methods:
        dets = [fn(f) for f in frames_all]
        px = [detection_metrics(d, g) for d, g in zip(dets, gts_all)]
        tg = [target_level_match(d, g) for d, g in zip(dets, gts_all)]
        row = {
            "dataset": name_tag,
            "split": args.split,
            "method": mname,
            "frames": len(frames_all),
            "Pd_pixel": float(np.mean([m["Pd"] for m in px])),
            "Fa_1e-3": float(np.mean([m["Fa_1e-3"] for m in px])),
            "F1_pixel": float(np.mean([m["F1"] for m in px])),
            "Pd_target": float(np.mean([m["Pd"] for m in tg])),
        }
        rows.append(row)
        print(
            "  {0}: 像素Pd={1:.4f} Fa×1e-3={2:.3f} F1={3:.4f} | 目标级Pd={4:.4f}".format(
                mname, row["Pd_pixel"], row["Fa_1e-3"], row["F1_pixel"], row["Pd_target"]
            )
        )
        if not args.no_video and len(frames_all) >= 10:
            vn = min(len(frames_all), args.video_max)
            make_video(
                frames_all[:vn],
                out_dir / f"det_{mname}.mp4",
                det_masks=dets[:vn],
                gt_masks=gts_all[:vn],
                fps=args.fps,
            )

    csv_path = out_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"指标已写入: {csv_path}")


if __name__ == "__main__":
    main()
