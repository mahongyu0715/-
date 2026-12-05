"""检查红外数据集目录结构，帮助确认 IRDST 下载后的组织方式。

运行：
    python scripts/inspect_dataset.py --data data/IRDST
它会输出：图像数量、分辨率分布、找到的标注文件、示例路径。
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2

IMG_EXTS = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}
GT_EXTS = {".png", ".bmp", ".txt"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="数据集根目录")
    ap.add_argument("--limit", type=int, default=5, help="每类展示几个示例")
    args = ap.parse_args()

    root = Path(args.data)
    if not root.exists():
        raise SystemExit(f"目录不存在: {root}")

    imgs = [p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS]
    print(f"根目录: {root}")
    print(f"图像文件总数: {len(imgs)}")

    shapes = Counter()
    for p in imgs:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is not None:
            shapes[img.shape] += 1
    print("分辨率分布:")
    for s, c in shapes.most_common(10):
        print(f"  {s}  x{c}")

    print("\n示例图像:")
    for p in imgs[: args.limit]:
        print(f"  {p.relative_to(root)}")

    print("\n可能的标注文件:")
    gts = [p for p in root.rglob("*") if p.suffix.lower() in GT_EXTS and "mask" in str(p).lower()]
    if not gts:
        gts = [p for p in root.rglob("*.txt")]
    print(f"标注候选数: {len(gts)}")
    for p in gts[: args.limit]:
        print(f"  {p.relative_to(root)}")

    # 尝试猜序列：图像所在子目录
    dirs = Counter(p.parent for p in imgs)
    print("\n图像所在子目录（前 20 个，按数量）:")
    for d, c in dirs.most_common(20):
        print(f"  {d.relative_to(root)}  x{c}")


if __name__ == "__main__":
    main()
