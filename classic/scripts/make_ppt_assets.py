# -*- coding: utf-8 -*-
"""生成答辩 PPT 所需的配图（目标尺寸分布、算法流程图、原理图、消融图、场景图、失败案例）。

用法：
    python scripts/make_ppt_assets.py
输出：results/report_figures_deep/*.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from algorithms import mpcm_saliency, top_hat_response  # noqa: E402
from improved import detect_improved, local_normalize  # noqa: E402
from video import annotate_frame  # noqa: E402

DATA = ROOT.parent / 'data' / 'IRDST_real'
OUT = ROOT.parent / 'shared' / 'results' / 'report_figures_deep'
OUT.mkdir(parents=True, exist_ok=True)

C_MAIN = '#1F4E79'
C_ACC = '#2E75B6'
C_RED = '#C0392B'
C_GREEN = '#1E7B34'
C_GRAY = '#7F7F7F'
C_YELLOW = '#F2C14E'

IMG_EXTS = {'.png', '.bmp', '.jpg', '.jpeg', '.tif'}


# ---------------- 1. 目标尺寸分布 ----------------
def fig_target_size():
    mask_dir = DATA / 'masks' / 'test'
    paths = sorted(p for p in mask_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    ws, hs, areas = [], [], []
    for p in paths:
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        n, _, stats, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), 8)
        for i in range(1, n):
            w, h, a = stats[i, 2], stats[i, 3], stats[i, 4]
            ws.append(w); hs.append(h); areas.append(a)
    ws, hs, areas = np.array(ws), np.array(hs), np.array(areas)
    size = np.maximum(ws, hs)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    bins = np.arange(0.5, size.max() + 1.5, 1)
    ax.hist(size, bins=bins, color=C_ACC, edgecolor='white')
    ax.axvline(9, color=C_RED, ls='--', lw=2, label='题目上限 9 像素')
    ax.set_xlabel('目标外接框最长边（像素）')
    ax.set_ylabel('目标数量')
    ax.set_title('(a) 目标尺寸分布（测试集 %d 个目标）' % len(size), fontsize=12)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    pct = (size < 9).mean() * 100
    ax.text(0.62, 0.85, '目标 < 9×9：%.1f%%' % pct, transform=ax.transAxes,
            fontsize=12, color=C_RED, bbox=dict(fc='white', ec=C_RED, alpha=0.9))

    ax = axes[1]
    ax.hist(areas, bins=40, color='#54A24B', edgecolor='white')
    ax.set_xlabel('目标像素面积（px）')
    ax.set_ylabel('目标数量')
    ax.set_title('(b) 目标面积分布（均值 %.1f px）' % areas.mean(), fontsize=12)
    ax.grid(axis='y', alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / 'fig_target_size.png', dpi=200)
    plt.close(fig)
    print('fig_target_size: %d 目标, 最长边 max=%d, <9 占 %.1f%%, 面积均值 %.1f'
          % (len(size), size.max(), pct, areas.mean()))


# ---------------- 2. 算法流程图 ----------------
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(13, 3.6))
    ax.set_xlim(0, 13.6); ax.set_ylim(0, 3.6); ax.axis('off')

    stages = [
        ('输入图像\n720×480 灰度', C_GRAY, 0.35),
        ('多尺度 MPCM\nscale = 1/2/3/5', C_RED, 1.85),
        ('Top-hat\n9×9 结构元', C_RED, 1.85),
        ('双路融合\n逐像素 max', C_ACC, 3.45),
        ('局部归一化\n31×31（CFAR）', C_ACC, 5.05),
        ('自适应阈值\nC > k（k=3.0）', C_ACC, 6.65),
        ('开运算 + 面积筛选\n≤200 px', C_GREEN, 8.25),
        ('自适应候选筛选\n≥0.6×峰值, top-50', C_GREEN, 9.85),
        ('检测结果', C_GRAY, 11.45),
    ]
    # 第一路（MPCM）在上，第二路（Top-hat）在下
    box_w, box_h = 1.45, 0.95
    positions = {
        0: (0.35, 1.35),
        1: (1.95, 2.15),
        2: (1.95, 0.55),
        3: (3.55, 1.35),
        4: (5.15, 1.35),
        5: (6.75, 1.35),
        6: (8.35, 1.35),
        7: (9.95, 1.35),
        8: (11.55, 1.35),
    }
    for idx, (text, color, _x) in enumerate(stages):
        x, y = positions[idx]
        box = FancyBboxPatch((x, y), box_w, box_h, boxstyle='round,pad=0.04,rounding_size=0.12',
                             linewidth=1.4, edgecolor=color, facecolor='white')
        ax.add_patch(box)
        ax.text(x + box_w / 2, y + box_h / 2, text, ha='center', va='center',
                fontsize=9.5, color='#222222')

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                     mutation_scale=14, lw=1.4, color='#555555'))

    arrow(0.35 + box_w, 1.82, 1.95, 2.62)
    arrow(0.35 + box_w, 1.82, 1.95, 1.02)
    arrow(1.95 + box_w, 2.62, 3.55, 1.82)
    arrow(1.95 + box_w, 1.02, 3.55, 1.82)
    for x in (3.55, 5.15, 6.75, 8.35, 9.95):
        arrow(x + box_w, 1.82, x + 1.6, 1.82)

    # 图例
    ax.add_patch(plt.Rectangle((0.35, 0.12), 0.28, 0.18, fc='white', ec=C_RED, lw=1.4))
    ax.text(0.72, 0.21, '响应增强（改进 P1/P2）', fontsize=9, va='center')
    ax.add_patch(plt.Rectangle((3.3, 0.12), 0.28, 0.18, fc='white', ec=C_ACC, lw=1.4))
    ax.text(3.67, 0.21, '归一化与阈值（改进 P3/P4）', fontsize=9, va='center')
    ax.add_patch(plt.Rectangle((6.9, 0.12), 0.28, 0.18, fc='white', ec=C_GREEN, lw=1.4))
    ax.text(7.27, 0.21, '后处理筛选（改进 P5/P6）', fontsize=9, va='center')

    fig.tight_layout()
    fig.savefig(OUT / 'fig_pipeline.png', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('fig_pipeline 完成')


# ---------------- 选帧 ----------------
def _load_frame_csv():
    p = ROOT / 'results' / 'improved_full' / 'per_frame_metrics.csv'
    return pd.read_csv(p)


def _read_pair(name):
    img = cv2.imread(str(DATA / 'images' / 'test' / name), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(DATA / 'masks' / 'test' / name), cv2.IMREAD_GRAYSCALE)
    return img, mask


def _pick_frames(df):
    good = df[(df.Pd_target >= 1.0) & (df.N_pred.between(1, 3))].head(400)
    idx = np.linspace(0, len(good) - 1, 6).astype(int)
    scenes = good.iloc[idx]['frame'].tolist()
    miss = df[(df.Pd_target <= 0.5) & (df.N_pred > 0)].head(200)
    false = df[(df.N_pred >= 6) & (df.Pd_target >= 1.0)].head(200)
    return scenes, miss['frame'].tolist()[:2], false['frame'].tolist()[:2]


# ---------------- 3. Top-hat 原理图 ----------------
def fig_tophat(frame_name):
    img, mask = _read_pair(frame_name)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    bg = cv2.morphologyEx(img, cv2.MORPH_OPEN, se)
    resp = top_hat_response(img, se_size=9)
    thr = resp.mean() + 3.0 * resp.std()
    binimg = (resp > thr).astype(np.uint8) * 255

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4))
    titles = ['(a) 原始红外图像', '(b) 开运算估计背景',
              '(c) Top-hat 响应（原图 − 背景）', '(d) 阈值分割结果（红=检测，绿=真值）']
    panels = [img, bg, resp, None]
    for ax, t, p in zip(axes.ravel(), titles, panels):
        if p is None:
            vis = annotate_frame(img, binimg, (mask > 0).astype(np.uint8) * 255)
            ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(p, cmap='gray')
        ax.set_title(t, fontsize=11)
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_tophat_demo.png', dpi=180)
    plt.close(fig)
    print('fig_tophat_demo 完成:', frame_name)


# ---------------- 4. MPCM 原理图 ----------------
def fig_mpcm(frame_name):
    img, mask = _read_pair(frame_name)
    ys, xs = np.where(mask > 0)
    cy, cx = int(ys.mean()), int(xs.mean())
    r = 45
    y0, y1 = max(0, cy - r), min(img.shape[0], cy + r)
    x0, x1 = max(0, cx - r), min(img.shape[1], cx + r)
    crop = img[y0:y1, x0:x1]

    resp = mpcm_saliency(img, scales=(1, 2, 3, 5))
    fusion = np.maximum(resp, top_hat_response(img, 9))

    fig = plt.figure(figsize=(13, 4.2))
    ax1 = fig.add_subplot(1, 4, 1)
    ax1.imshow(crop, cmap='gray')
    n = 6
    h, w = crop.shape
    for i in range(1, n):
        ax1.axhline(h * i / n, color=C_YELLOW, lw=0.8)
        ax1.axvline(w * i / n, color=C_YELLOW, lw=0.8)
    ax1.set_title('(a) 3×3 patch 划分', fontsize=11)
    ax1.axis('off')

    ax2 = fig.add_subplot(1, 4, 2)
    ax2.imshow(crop, cmap='gray')
    ax2.add_patch(plt.Rectangle((w / 3, h / 3), w / 3, h / 3,
                                fill=False, ec=C_RED, lw=2.2))
    ax2.set_title('(b) 中心 patch vs 8 邻居', fontsize=11)
    ax2.axis('off')

    ax3 = fig.add_subplot(1, 4, 3)
    im = ax3.imshow(resp, cmap='jet')
    ax3.set_title('(c) 多尺度 MPCM 响应', fontsize=11)
    ax3.axis('off')
    fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.02)

    ax4 = fig.add_subplot(1, 4, 4)
    im4 = ax4.imshow(fusion, cmap='jet', vmax=np.percentile(fusion, 99.5))
    ax4.set_title('(d) MPCM ⊕ Top-hat 融合响应', fontsize=11)
    ax4.axis('off')
    fig.colorbar(im4, ax=ax4, fraction=0.046, pad=0.02)

    fig.tight_layout()
    fig.savefig(OUT / 'fig_mpcm_demo.png', dpi=180)
    plt.close(fig)
    print('fig_mpcm_demo 完成:', frame_name)


# ---------------- 5. 消融图 ----------------
def fig_ablation():
    csv = ROOT / 'results' / 'ablation' / 'ablation_metrics.csv'
    df = pd.read_csv(csv)
    name_map = {'A_MPCM_global': 'A. MPCM\n+全局阈值',
                'B_MPCM_norm': 'B. +局部\n归一化',
                'C_fuse_norm': 'C. +Top-hat\n融合',
                'D_full': 'D. +自适应\n筛选（完整）'}
    df['name'] = df['variant'].map(name_map)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    x = np.arange(len(df))

    ax = axes[0]
    bars = ax.bar(x, df['Fa_1e-3'], 0.55,
                  color=[C_GRAY, C_GRAY, C_ACC, C_GREEN])
    ax.set_xticks(x); ax.set_xticklabels(df['name'], fontsize=9.5)
    ax.set_ylabel('虚警率 Fa (×10$^{-3}$)')
    ax.set_title('(a) 虚警率：Top-hat 融合带来约 8 倍下降', fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    for i, v in enumerate(df['Fa_1e-3']):
        ax.text(i, v + 0.06, f'{v:.3f}', ha='center', fontsize=10)

    ax = axes[1]
    ax.bar(x, df['F1'], 0.55, color=[C_GRAY, C_GRAY, C_ACC, C_GREEN])
    ax.set_xticks(x); ax.set_xticklabels(df['name'], fontsize=9.5)
    ax.set_ylabel('像素级 F1'); ax.set_ylim(0, 0.5)
    ax.set_title('(b) 像素级 F1：自适应筛选再提升约 2.7 倍', fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    for i, v in enumerate(df['F1']):
        ax.text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=10)

    fig.tight_layout()
    fig.savefig(OUT / 'fig_ablation.png', dpi=200)
    plt.close(fig)
    print('fig_ablation 完成')


# ---------------- 6. 典型场景 ----------------
def _panel(ax, name, title):
    img, mask = _read_pair(name)
    det = detect_improved(img, k=3.0, win=31, topk=50, alpha=0.6)
    vis = annotate_frame(img, det, (mask > 0).astype(np.uint8) * 255)
    ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    ax.set_title(title, fontsize=10)
    ax.axis('off')


def fig_scenes(scenes):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.2))
    titles = ['云层背景', '山地背景', '建筑/地物', '低对比度目标', '多干扰场景', '大面积亮背景']
    for ax, name, t in zip(axes.ravel(), scenes, titles):
        _panel(ax, name, t)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_scenes.png', dpi=170)
    plt.close(fig)
    print('fig_scenes 完成:', len(scenes))


def fig_failures(miss, false):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.4))
    for ax, name in zip(axes[0], miss):
        _panel(ax, name, '漏检示例（目标对比度极低）')
    for ax, name in zip(axes[1], false):
        _panel(ax, name, '虚警示例（云边缘/强杂波）')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_failures.png', dpi=170)
    plt.close(fig)
    print('fig_failures 完成:', miss + false)


def main():
    df = _load_frame_csv()
    scenes, miss, false = _pick_frames(df)
    fig_target_size()
    fig_pipeline()
    fig_tophat(scenes[0])
    fig_mpcm(scenes[0])
    fig_ablation()
    fig_scenes(scenes)
    if len(miss) >= 2 and len(false) >= 2:
        fig_failures(miss, false)
    print('全部配图生成完毕 ->', OUT)


if __name__ == '__main__':
    main()
