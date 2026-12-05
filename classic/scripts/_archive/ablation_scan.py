"""消融参数扫描：让各变体在相近虚警水平下比较。

用法：
    python scripts/_archive/ablation_scan.py --frames 300
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from improved import (  # noqa: E402
    detect_improved,
    local_normalize,
    mpcm_response,
    top_hat_response,
)
from metrics import detection_metrics, target_level_match  # noqa: E402


def global_threshold(resp: np.ndarray, k: float) -> np.ndarray:
    th = float(resp.mean()) + k * float(resp.std())
    return (resp > th).astype(np.uint8) * 255


def _row(imgs, gts, fn, name, k_desc):
    pds, fas, f1s = [], [], []
    for im, g in zip(imgs, gts):
        d = fn(im)
        pds.append(target_level_match(d, g)["Pd"])
        px = detection_metrics(d, g)
        fas.append(px["Fa_1e-3"])
        f1s.append(px["F1"])
    return {
        "variant": name,
        "param": k_desc,
        "frames": len(imgs),
        "Pd_target": float(np.mean(pds)),
        "Fa_1e-3": float(np.mean(fas)),
        "F1": float(np.mean(f1s)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT.parent / "data" / "IRDST_real"))
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--out", default=str(ROOT / "results" / "ablation"))
    args = ap.parse_args()

    paths = sorted(glob.glob(str(Path(args.data) / "images" / "test" / "*.png")))[: args.frames]
    imgs, gts = [], []
    for p in paths:
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        mk = cv2.imread(p.replace("images", "masks"), cv2.IMREAD_GRAYSCALE)
        if im is None or mk is None:
            continue
        imgs.append(im)
        gts.append((mk > 0).astype(np.uint8) * 255)
    print(f"消融扫描: {len(imgs)} 帧")

    mp = lambda im: mpcm_response(im, scales=(2, 3, 5))  # noqa: E731
    rows = []
    for k in (4.0, 4.5, 5.0, 5.5, 6.0):
        rows.append(_row(imgs, gts, lambda im, k=k: global_threshold(mp(im), k), "A_MPCM_global", f"k={k}"))
    for k in (3.5, 4.0, 4.5, 5.0):
        rows.append(_row(imgs, gts, lambda im, k=k: global_threshold(local_normalize(mp(im), 31), k), "B_MPCM_norm", f"k={k}"))
    for k in (3.5, 4.0, 4.5, 5.0):
        rows.append(
            _row(
                imgs,
                gts,
                lambda im, k=k: global_threshold(local_normalize(np.maximum(mp(im), top_hat_response(im, 9)), 31), k),
                "C_fuse_norm",
                f"k={k}",
            )
        )
    rows.append(_row(imgs, gts, lambda im: detect_improved(im, k=3.0, win=31, topk=10), "D_full", "k=3.0,topk=10"))

    for r in rows:
        print(f"  {r['variant']:16s} {r['param']:12s}: 目标级Pd={r['Pd_target']:.4f} Fa×1e-3={r['Fa_1e-3']:.3f} F1={r['F1']:.4f}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "ablation_scan.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"已写入: {out / 'ablation_scan.csv'}")


if __name__ == "__main__":
    main()
