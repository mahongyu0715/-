"""在数据集序列上跑传统基线（Top-hat / MPCM），输出指标与检测视频。

用法：
    # 先在真实数据上跑一遍（自动适配图/掩码/标注）
    python scripts/_archive/run_baseline.py --data data/IRDST --out results/IRDST

标注支持：
1. 每帧同名的掩码图（png/bmp，与原图同尺寸，非零像素为真值），
   放在同目录或同级 masks 目录；
2. 每帧同名的 .txt，每行 "cx cy [w h]" 或 "x1 y1 x2 y2"（像素坐标）。
找不到真值时只生成检测视频（--no-gt）。
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from algorithms import detect_mpcm, detect_top_hat  # noqa: E402
from metrics import detection_metrics, target_level_match  # noqa: E402
from video import make_video  # noqa: E402

IMG_EXTS = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}


def read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"无法读取: {path}")
    return img


def _mask_from_txt(txt: Path, shape: tuple[int, int]) -> np.ndarray | None:
    h, w = shape
    mask = np.zeros((h, w), np.uint8)
    try:
        lines = [ln.strip() for ln in txt.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    except OSError:
        return None
    for ln in lines:
        nums = [float(x) for x in ln.replace(",", " ").split() if _is_number(x)]
        if len(nums) == 2:  # cx cy
            x, y = int(round(nums[0])), int(round(nums[1]))
            cv2.circle(mask, (x, y), 4, 255, -1)
        elif len(nums) == 3:  # cx cy r
            cv2.circle(mask, (int(nums[0]), int(nums[1])), int(nums[2]), 255, -1)
        elif len(nums) == 4:  # 兼容 x1 y1 x2 y2 与 cx cy w h
            x1, y1, x3, y3 = nums
            if x3 > x1 and y3 > y1 and (x3 - x1) > 4 and (y3 - y1) > 4:
                cv2.rectangle(mask, (int(x1), int(y1)), (int(x3), int(y3)), 255, -1)
            else:
                cx, cy, bw, bh = nums
                cv2.rectangle(
                    mask,
                    (int(cx - bw / 2), int(cy - bh / 2)),
                    (int(cx + bw / 2), int(cy + bh / 2)),
                    255,
                    -1,
                )
    return mask if mask.any() else None


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def find_gt(img_path: Path) -> np.ndarray | None:
    """按约定查找与 img_path 对应的真值掩码。"""
    for ext in (".png", ".bmp"):
        cand = img_path.with_suffix(ext)
        if cand.exists():
            m = cv2.imread(str(cand), cv2.IMREAD_GRAYSCALE)
            if m is not None and m.shape == cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE).shape:
                return (m > 0).astype(np.uint8) * 255
    # masks 目录
    for parent in [img_path.parent, img_path.parent.parent]:
        for sub in ("mask", "masks", "Mask", "Masks", "gt", "GT"):
            d = parent / sub
            cand = d / img_path.name
            if cand.exists():
                m = cv2.imread(str(cand), cv2.IMREAD_GRAYSCALE)
                if m is not None:
                    return (m > 0).astype(np.uint8) * 255
    # txt 标注
    txt = img_path.with_suffix(".txt")
    if txt.exists():
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        return _mask_from_txt(txt, img.shape)
    return None


def iter_sequences(data_root: Path) -> list[list[Path]]:
    """按父目录分组，返回序列列表（每个序列是按文件名排序的图像路径）。"""
    groups: dict[Path, list[Path]] = {}
    for p in data_root.rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            groups.setdefault(p.parent, []).append(p)
    seqs = []
    for d, files in groups.items():
        files.sort(key=lambda x: x.name)
        seqs.append(files)
    seqs.sort(key=lambda s: str(s[0].parent))
    return seqs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="数据集根目录")
    ap.add_argument("--out", default="results/IRDST", help="输出目录")
    ap.add_argument("--method", default="both", choices=["tophat", "mpcm", "both"])
    ap.add_argument("--k", type=float, default=4.5, help="阈值系数（均值 + k·std）")
    ap.add_argument("--ratio", type=float, default=0.002, help="掩码像素占比上限")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--no-gt", action="store_true", help="没有真值标注时只出视频")
    args = ap.parse_args()

    data_root = Path(args.data)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    methods = []
    if args.method in ("tophat", "both"):
        methods.append(("tophat", lambda im: detect_top_hat(im, se_size=9, k=args.k, max_ratio=args.ratio)))
    if args.method in ("mpcm", "both"):
        methods.append(("mpcm", lambda im: detect_mpcm(im, scales=(3, 5, 7), k=args.k, max_ratio=args.ratio)))

    seqs = iter_sequences(data_root)
    print(f"发现 {len(seqs)} 个序列目录")
    rows = []
    for si, seq in enumerate(seqs):
        name = seq[0].parent.name
        print(f"[{si + 1}/{len(seqs)}] {name}  帧数={len(seq)}")
        frames = [read_gray(p) for p in seq]
        gts = [find_gt(p) for p in seq]
        has_gt = all(g is not None for g in gts) and not args.no_gt

        for mname, fn in methods:
            dets = [fn(f) for f in frames]
            if has_gt:
                px = [detection_metrics(d, g) for d, g in zip(dets, gts)]
                tg = [target_level_match(d, g) for d, g in zip(dets, gts)]
                row = {
                    "sequence": name,
                    "frames": len(frames),
                    "method": mname,
                    "Pd_pixel": float(np.mean([m["Pd"] for m in px])),
                    "Fa_1e-3": float(np.mean([m["Fa_1e-3"] for m in px])),
                    "F1_pixel": float(np.mean([m["F1"] for m in px])),
                    "Pd_target": float(np.mean([m["Pd"] for m in tg])),
                }
                rows.append(row)
                print(
                    "    {0}: 像素P d={1:.3f} Fa×1e-3={2:.3f} F1={3:.3f} 目标级Pd={4:.3f}".format(
                        mname, row["Pd_pixel"], row["Fa_1e-3"], row["F1_pixel"], row["Pd_target"]
                    )
                )
            if not args.no_video:
                vname = f"{name}_{mname}.mp4" if len(methods) > 1 else f"{name}.mp4"
                make_video(frames, out_dir / vname, det_masks=dets, gt_masks=gts if has_gt else None, fps=args.fps)

    if rows:
        csv_path = out_dir / "metrics.csv"
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n指标已写入: {csv_path}")


if __name__ == "__main__":
    main()
