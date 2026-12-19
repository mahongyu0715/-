"""阈值敏感性 / ROC 分析：扫描阈值 k，得到三种方法（及消融 A/D）的 Pd-Fa 曲线。

输出：
    results/roc/roc_points.csv
    docs/report_figures/fig8_roc.png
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

from algorithms import (  # noqa: E402
    adaptive_threshold,
    detect_mpcm,
    detect_top_hat,
    mpcm_saliency,
    top_hat_response,
)
from improved import detect_improved  # noqa: E402
from metrics import detection_metrics, target_level_match  # noqa: E402

IMG_EXTS = {".png", ".bmp", ".jpg", ".jpeg", ".tif"}
SCALES = (1, 2, 3, 5)


def _detect(im: np.ndarray, method: str, k: float) -> np.ndarray:
    # 与 eval_baseline_mp.py（表 2）保持同一阈值机制：adaptive_threshold + max_ratio=0.002
    if method == "tophat":
        return detect_top_hat(im, se_size=9, k=k, max_ratio=0.002)
    if method == "mpcm":
        return detect_mpcm(im, scales=SCALES, k=k, max_ratio=0.002)
    if method == "improved":
        return detect_improved(im, k=k, win=31, topk=50, alpha=0.6)
    if method == "ablation_A":
        resp = mpcm_saliency(im, scales=SCALES)
        th = float(resp.mean()) + k * float(resp.std())
        return (resp > th).astype(np.uint8) * 255
    raise ValueError(method)


def _eval_one(task: tuple[str, str, str, float]) -> dict:
    img_path, mask_path, method, k = task
    im = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    mk = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    gt = (mk > 0).astype(np.uint8) * 255
    det = _detect(im, method, k)
    px = detection_metrics(det, gt)
    tg = target_level_match(det, gt)
    return {
        "method": method,
        "k": k,
        "Pd_pixel": px["Pd"],
        "Fa_1e-3": px["Fa_1e-3"],
        "F1": px["F1"],
        "Pd_target": tg["Pd"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT.parent / "data" / "IRDST_real"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "results" / "roc"))
    args = ap.parse_args()

    data = Path(args.data)
    img_dir = data / "images" / args.split
    mask_dir = data / "masks" / args.split
    paths = [p for p in sorted(img_dir.iterdir()) if p.suffix.lower() in IMG_EXTS][: args.frames]

    k_grid = {
        "tophat": [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5],
        "mpcm": [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5],
        "improved": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
        "ablation_A": [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.5],
    }
    tasks = []
    for method, ks in k_grid.items():
        for k in ks:
            tasks += [(str(p), str(mask_dir / p.name), method, k) for p in paths]

    t0 = time.time()
    print(f"ROC 扫描: {len(tasks)} 次检测, workers={args.workers}")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(_eval_one, tasks, chunksize=32)):
            rows.append(r)
            if (i + 1) % 4000 == 0:
                print(f"  已处理 {i + 1}/{len(tasks)}, 用时 {time.time() - t0:.0f}s")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "roc_points.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["method", "k", "Pd_pixel", "Fa_1e-3", "F1", "Pd_target"])
        w.writeheader()
        w.writerows(rows)

    import collections
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        agg[(r["method"], r["k"])]["pd"].append(r["Pd_pixel"])
        agg[(r["method"], r["k"])]["fa"].append(r["Fa_1e-3"])
        agg[(r["method"], r["k"])]["pdt"].append(r["Pd_target"])

    print("method, k, pixel_Pd, Fa(1e-3), target_Pd")
    for (m, k) in sorted(agg, key=lambda x: (x[0], x[1])):
        d = agg[(m, k)]
        print(f"{m:10s} k={k:4.1f}  Pd={np.mean(d['pd']):.4f} Fa={np.mean(d['fa']):.4f} Pd_t={np.mean(d['pdt']):.4f}")

    # 生成图
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8))
    styles = {
        "tophat": ("Top-hat", "#7F7F7F", "-"),
        "mpcm": ("MPCM", "#1F77B4", "-"),
        "improved": ("改进 V2", "#D62728", "-"),
        "ablation_A": ("消融 A（MPCM+全局阈值）", "#2CA02C", "--"),
    }
    for method, (label, color, ls) in styles.items():
        pts = sorted([(np.mean(agg[(m, k)]["fa"]), np.mean(agg[(m, k)]["pd"]), k)
                      for (m, k) in agg if m == method], key=lambda t: t[0])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        axs[0].plot(xs, ys, marker="o", ms=4, color=color, ls=ls, label=label)
        axs[0].annotate(f"{pts[0][2]:.1f}", (xs[0], ys[0]), fontsize=7)
        axs[0].annotate(f"{pts[-1][2]:.1f}", (xs[-1], ys[-1]), fontsize=7)
        pt = sorted([(np.mean(agg[(m, k)]["fa"]), np.mean(agg[(m, k)]["pdt"]), k)
                     for (m, k) in agg if m == method], key=lambda t: t[0])
        axs[1].plot([p[0] for p in pt], [p[1] for p in pt], marker="o", ms=4, color=color, ls=ls, label=label)
    axs[0].set_xlabel("Fa（×10⁻³）")
    axs[0].set_ylabel("像素级 Pd")
    axs[0].set_title("像素级 Pd-Fa 曲线（扫描阈值 k）")
    axs[1].set_xlabel("Fa（×10⁻³）")
    axs[1].set_ylabel("目标级 Pd")
    axs[1].set_title("目标级 Pd-Fa 曲线（扫描阈值 k）")
    for a in axs:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    out_fig = ROOT.parent / "docs" / "report_figures" / "fig8_roc.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("ROC 图已保存:", out_fig)


if __name__ == "__main__":
    main()
