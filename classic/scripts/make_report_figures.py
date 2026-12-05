"""生成课程设计报告插图（v3：按审阅意见重画）。

fig1_baseline.png    基线原理示意（2×2 大图）
fig2_flow.png        改进算法流程图（紧凑无空白）
fig3_compare.png     检测对比（2×2 大图，最佳帧）
fig4_metrics.png     全量指标对比
fig5_ablation.png    消融实验
fig6_video.png       检测视频帧
fig_fail_cloud.png   失败案例一：浓云背景虚警
fig_fail_miss.png    失败案例二：弱目标漏检
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from algorithms import detect_mpcm, detect_top_hat  # noqa: E402
from improved import detect_improved  # noqa: E402
from video import annotate_frame  # noqa: E402
from metrics import target_level_match  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = ROOT / "docs" / "report_figures"
DATA = ROOT.parent / "data" / "IRDST_real"
FINAL = dict(k=3.0, win=31, topk=50, alpha=0.6)
BEST_FRAME = "00000004.png"
FAIL_CLOUD = "00000020.png"
FAIL_MISS = "00000053.png"


def _load(name: str):
    img = cv2.imread(str(DATA / "images" / "test" / name), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(DATA / "masks" / "test" / name), cv2.IMREAD_GRAYSCALE)
    gt = (mask > 0).astype(np.uint8) * 255 if mask is not None else None
    return img, gt


def fig_flow() -> None:
    fig, ax = plt.subplots(figsize=(4.8, 7.6))
    ax.set_xlim(0, 4.8)
    ax.set_ylim(0.9, 8.1)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec):
        b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.1",
                           fc=fc, ec=ec, lw=1.3)
        ax.add_patch(b)
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center",
                fontsize=9.2, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center",
                fontsize=7.6, color="#444444")

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=11, color="#555555", lw=1.1,
                                     shrinkA=3, shrinkB=3))

    # 8 行，纵向排列
    box(1.3, 7.35, 2.2, 0.55, "输入红外图像", "720×480 灰度", "#E8F0FE", "#1F4E79")
    box(0.3, 6.45, 1.9, 0.55, "多尺度 MPCM", "scales = 1,2,3,5", "#FFF3E0", "#B45F06")
    box(2.6, 6.45, 1.9, 0.55, "Top-hat", "se = 9×9", "#FFF3E0", "#B45F06")
    box(1.3, 5.55, 2.2, 0.55, "响应融合", "逐像素取 max", "#E2F0D9", "#38761D")
    box(1.3, 4.65, 2.2, 0.55, "局部归一化", "CFAR, win = 31", "#E2F0D9", "#38761D")
    box(1.3, 3.75, 2.2, 0.55, "阈值分割", "C > μ + 3σ", "#D9E2F3", "#1F4E79")
    box(1.3, 2.85, 2.2, 0.55, "形态学后处理", "开运算 + 面积≤200", "#D9E2F3", "#1F4E79")
    box(1.3, 1.95, 2.2, 0.55, "自适应筛选", "峰值 ≥ 60%·max", "#D9E2F3", "#1F4E79")
    box(1.3, 1.05, 2.2, 0.55, "输出检测结果", "目标位置 + 数量", "#FCE4D6", "#C00000")

    arrow(2.0, 7.35, 1.25, 7.0)    # 输入 → MPCM
    arrow(2.8, 7.35, 3.55, 7.0)    # 输入 → Top-hat
    arrow(1.25, 6.45, 1.75, 6.1)   # MPCM → 融合
    arrow(3.55, 6.45, 3.05, 6.1)   # Top-hat → 融合
    arrow(2.4, 5.55, 2.4, 5.2)     # 融合 → 归一化
    arrow(2.4, 4.65, 2.4, 4.3)     # 归一化 → 阈值
    arrow(2.4, 3.75, 2.4, 3.4)     # 阈值 → 开运算
    arrow(2.4, 2.85, 2.4, 2.5)     # 开运算 → 自适应
    arrow(2.4, 1.95, 2.4, 1.6)     # 自适应 → 输出

    fig.tight_layout(pad=0.15)
    fig.savefig(OUT / "fig2_flow.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("fig2_flow.png")

def fig_baseline() -> None:
    img, gt = _load("00000010.png")
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    opening = cv2.morphologyEx(img, cv2.MORPH_OPEN, se)
    tophat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, se)

    fig, axs = plt.subplots(2, 2, figsize=(12, 9.2))
    axs[0, 0].imshow(img, cmap="gray")
    axs[0, 0].set_title("(a) 原始红外图像", fontsize=12)
    axs[0, 1].imshow(opening, cmap="gray")
    axs[0, 1].set_title("(b) 开运算背景估计", fontsize=12)
    axs[1, 0].imshow(tophat, cmap="inferno")
    axs[1, 0].set_title("(c) Top-hat 响应 = (a) − (b)", fontsize=12)

    ax = axs[1, 1]
    ax.imshow(img, cmap="gray")
    h, w = img.shape
    cx, cy = w // 2, h // 2
    s = 70
    for dx in (-s, 0, s):
        for dy in (-s, 0, s):
            ax.add_patch(Rectangle((cx + dx - s // 2, cy + dy - s // 2), s, s,
                                   fill=False, ec="lime", lw=1.6))
    ax.add_patch(Rectangle((cx - s // 2, cy - s // 2), s, s, fill=False, ec="red", lw=2.4))
    ax.set_title("(d) MPCM：中心 patch（红）与 8 邻居（绿）", fontsize=12)
    for a in axs.flat:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_baseline.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("fig1_baseline.png")


def fig_dataset() -> None:
    img, gt = _load(BEST_FRAME)
    overlay = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    ys, xs = np.where(gt > 0)
    for y, x in zip(ys, xs):
        cv2.circle(overlay, (x, y), 3, (0, 255, 0), 1)
    x0, y0 = max(0, int(xs.min()) - 25), max(0, int(ys.min()) - 25)
    crop = cv2.resize(overlay[y0:y0 + 90, x0:x0 + 120], (360, 270), interpolation=cv2.INTER_NEAREST)

    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    axs[0].imshow(img, cmap="gray")
    axs[0].set_title("红外图像（720×480）")
    axs[1].imshow(gt, cmap="gray")
    axs[1].set_title("像素级真值掩码")
    axs[2].imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    axs[2].set_title("目标局部放大")
    for a in axs:
        a.axis("off")
    fig.suptitle("IRDST 数据集示例")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_dataset.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("fig3_dataset.png")


def fig_compare() -> None:
    img, gt = _load(BEST_FRAME)
    dets = [
        ("Top-hat", detect_top_hat(img, se_size=9, k=4.5, max_ratio=0.002)),
        ("MPCM", detect_mpcm(img, scales=(1, 2, 3, 5), k=4.5, max_ratio=0.002)),
        ("改进 V2（本文）", detect_improved(img, **FINAL)),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5))
    axs[0, 0].imshow(annotate_frame(img, det_mask=None, gt_mask=gt)[:, :, ::-1])
    axs[0, 0].set_title("(a) 原图 + 真值（绿圈）", fontsize=12)
    for i, (name, det) in enumerate(dets, start=1):
        ax = axs.flat[i]
        vis = annotate_frame(img, det_mask=det, gt_mask=gt)
        ax.imshow(vis[:, :, ::-1])
        ax.set_title(f"({chr(97 + i)}) {name}（红框）", fontsize=12)
    for a in axs.flat:
        a.axis("off")
    fig.suptitle(f"同一帧检测结果对比（{BEST_FRAME}）：基线产生大量虚警，改进算法仅检出真实目标",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_compare.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("fig4_compare.png")


def fig_fail_cloud() -> None:
    img, gt = _load(FAIL_CLOUD)
    det = detect_improved(img, **FINAL)
    tg = target_level_match(det, gt)
    n_det = cv2.connectedComponentsWithStats((det > 0).astype(np.uint8), 8)[0] - 1
    fa = max(0, n_det - tg["TP"])
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    axs[0].imshow(annotate_frame(img, det_mask=None, gt_mask=gt)[:, :, ::-1])
    axs[0].set_title(f"(a) 原图 + 真值（{tg['N_gt']} 个目标，绿圈）", fontsize=11)
    axs[1].imshow(annotate_frame(img, det_mask=det, gt_mask=gt)[:, :, ::-1])
    axs[1].set_title(f"(b) 改进 V2 检测：{tg['TP']} 个真目标 + {fa} 个云边缘虚警", fontsize=11)
    for a in axs:
        a.axis("off")
    fig.suptitle(f"失败案例一：浓云背景（{FAIL_CLOUD}）", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig_fail_cloud.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("fig_fail_cloud.png")


def fig_fail_miss() -> None:
    img, gt = _load(FAIL_MISS)
    det = detect_improved(img, **FINAL)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    axs[0].imshow(annotate_frame(img, det_mask=None, gt_mask=gt)[:, :, ::-1])
    axs[0].set_title("(a) 原图 + 真值（绿圈）", fontsize=11)
    axs[1].imshow(annotate_frame(img, det_mask=det, gt_mask=gt)[:, :, ::-1])
    axs[1].set_title("(b) 改进 V2 检测：目标未被检出（漏检）", fontsize=11)
    for a in axs:
        a.axis("off")
    fig.suptitle(f"失败案例二：极弱目标漏检（{FAIL_MISS}）", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "fig_fail_miss.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("fig_fail_miss.png")


def fig_metrics() -> None:
    methods = ["Top-hat", "MPCM", "改进 V2"]
    pd = [0.369, 0.754, 0.904]
    fa = [1.82, 1.92, 0.145]
    f1 = [0.017, 0.021, 0.399]
    pdt = [0.504, 0.940, 0.958]
    f1t = [0.015, 0.010, 0.515]

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    x = np.arange(3)
    w = 0.25
    w = 0.2
    axs[0].bar(x - 1.5 * w, pd, w, label="像素级 Pd", color="#2E75B6")
    axs[0].bar(x - 0.5 * w, pdt, w, label="目标级 Pd", color="#70AD47")
    axs[0].bar(x + 0.5 * w, f1, w, label="像素级 F1", color="#ED7D31")
    axs[0].bar(x + 1.5 * w, f1t, w, label="目标级 F1", color="#FFC000")
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(methods)
    axs[0].set_ylim(0, 1.1)
    axs[0].set_title("检测率与 F1 对比")
    axs[0].legend(fontsize=8)
    axs[0].grid(axis="y", alpha=0.3)

    bars = axs[1].bar(methods, fa, color=["#A6A6A6", "#A6A6A6", "#2E75B6"])
    for b, v in zip(bars, fa):
        axs[1].text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", fontsize=9)
    axs[1].set_title("虚警率 Fa（×1e-3，越低越好）")
    axs[1].set_ylim(0, 2.3)
    axs[1].grid(axis="y", alpha=0.3)

    fig.suptitle("IRDST test 全量 8,130 帧：基线 vs 改进")
    fig.tight_layout()
    fig.savefig(OUT / "fig5_metrics.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("fig5_metrics.png")


def fig_ablation() -> None:
    variants = ["A. MPCM\n+全局阈值", "B. +局部\n归一化", "C. +Top-hat\n融合", "D. +自适应\n筛选"]
    pd = [0.981, 0.997, 0.976, 0.954]
    fa = [3.14, 2.83, 0.351, 0.143]
    f1 = [0.019, 0.010, 0.145, 0.397]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(4)
    w = 0.3
    ax.bar(x - w, pd, w, label="目标级 Pd", color="#70AD47")
    ax.bar(x, f1, w, label="F1", color="#ED7D31")
    ax2 = ax.twinx()
    ax2.bar(x + w, fa, w, label="Fa（×1e-3）", color="#A6A6A6")
    ax.set_xticks(x)
    ax.set_xticklabels(variants)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Pd / F1")
    ax2.set_ylabel("Fa（×1e-3）")
    ax.set_title("消融实验（600 帧）：逐步加入改进组件")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig6_ablation.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("fig6_ablation.png")


def fig_video() -> None:
    cap = cv2.VideoCapture(str(ROOT / "results" / "improved_full" / "detection_3000.mp4"))
    ok, frame = cap.read()
    cap.release()
    if ok:
        cv2.imwrite(str(OUT / "fig7_video.png"), frame)
        print("fig7_video.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_baseline()
    fig_flow()
    fig_dataset()
    fig_compare()
    fig_fail_cloud()
    fig_fail_miss()
    fig_metrics()
    fig_ablation()
    fig_video()
    print("全部报告插图已生成:", OUT)


if __name__ == "__main__":
    main()
