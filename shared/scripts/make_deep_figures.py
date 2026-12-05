# -*- coding: utf-8 -*-
"""生成深度学习对比实验的图表（报告/PPT 用）。

数据来源：
- 训练日志：deep/log/IRDST-real_RDIAN_*.txt（每 epoch loss + 每 5 epoch 的 800 帧快速评测）
- 统一口径指标：shared/results/basicirstd_rdian/summary.csv（epoch40）
                shared/results/basicirstd_rdian_epoch15/summary.csv（epoch15）
                classic/results/improved_full/summary.csv（改进 V2）
                classic/results/compare/compare_metrics.csv（Top-hat / MPCM）

用法（在 shared 目录下运行）：
    cd shared; python scripts/make_deep_figures.py
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results' / 'report_figures_deep'
BIRSTD_LOG = ROOT.parent / 'deep' / 'log'

C_TRAD = '#4C78A8'
C_DEEP = '#E45756'
C_BASE = '#B0B0B0'
C_RED = '#C0392B'
C_GREEN = '#1E7B34'


def parse_train_log() -> pd.DataFrame:
    """解析 RDIAN 训练日志：每 epoch 的 loss，以及每 5 epoch 的评测指标。"""
    logs = sorted(BIRSTD_LOG.glob('IRDST-real_RDIAN_Sat_Dec__5_01_49_03_2026.txt'))
    if not logs:
        logs = sorted(BIRSTD_LOG.glob('IRDST-real_RDIAN_*.txt'))
    text = logs[-1].read_text(encoding='utf-8', errors='ignore')

    losses = [(int(m.group(1)), float(m.group(2)))
              for m in re.finditer(r'Epoch---(\d+), total_loss---([\d.]+)', text)]

    evals = []
    cur = None
    for line in text.splitlines():
        m_miou = re.search(r'pixAcc, mIoU:\s*\(([\d.]+),\s*np\.float64\(([\d.]+)\)\)', line)
        if m_miou:
            cur = {'pixAcc': float(m_miou.group(1)), 'mIoU': float(m_miou.group(2))}
            continue
        m_pd = re.search(r'PD, FA:\s*\(([\d.eE+-]+),\s*([\d.eE+-]+)\)', line)
        if m_pd and cur is not None:
            cur['PD'] = float(m_pd.group(1))
            cur['FA'] = float(m_pd.group(2)) * 1e3
            evals.append(cur)
            cur = None

    df_loss = pd.DataFrame(losses, columns=['epoch', 'loss'])
    epochs = list(range(5, 5 * (len(evals) + 1), 5))
    df_eval = pd.DataFrame(evals)
    df_eval.insert(0, 'epoch', epochs[:len(df_eval)])
    return df_loss, df_eval


def fig_loss(df_loss: pd.DataFrame, df_eval: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    axes[0].plot(df_loss['epoch'], df_loss['loss'], color=C_DEEP, lw=1.8)
    axes[0].set_xlabel('训练轮次 (epoch)')
    axes[0].set_ylabel('训练损失 (SoftIoU)')
    axes[0].set_title('(a) RDIAN 训练损失曲线', fontsize=12)
    axes[0].grid(alpha=0.3)
    axes[0].set_xlim(1, df_loss['epoch'].max())

    axes[1].plot(df_eval['epoch'], df_eval['mIoU'], 'o-', color=C_DEEP, lw=1.8, ms=4, label='mIoU')
    axes[1].plot(df_eval['epoch'], df_eval['PD'], 's--', color=C_TRAD, lw=1.5, ms=4, label='目标级 PD')
    axes[1].set_xlabel('训练轮次 (epoch)')
    axes[1].set_ylabel('指标值')
    axes[1].set_title('(b) 快速验证集指标（800 帧）', fontsize=12)
    axes[1].legend(loc='lower right')
    axes[1].grid(alpha=0.3)
    axes[1].set_ylim(0.5, 1.02)

    fig.tight_layout()
    fig.savefig(OUT / 'fig_rdian_training.png', dpi=200)
    plt.close(fig)


def load_summaries() -> pd.DataFrame:
    rows = []

    cmp_csv = ROOT.parent / 'classic' / 'results' / 'compare' / 'compare_metrics.csv'
    if cmp_csv.exists():
        df = pd.read_csv(cmp_csv)
        name_map = {'tophat': 'Top-hat', 'mpcm': 'MPCM',
                    'improved_final': '改进 V2', 'improved_pure_k4.0': '改进 V2 (k=4.0)'}
        for _, r in df.iterrows():
            if r['method'] in name_map:
                rows.append({'method': name_map[r['method']], 'Pd_pixel': r['Pd_pixel'],
                             'Fa_1e-3': r['Fa_1e-3'], 'F1': r['F1_pixel'] if 'F1_pixel' in r else np.nan,
                             'Pd_target': r['Pd_target'], 'F1_target': np.nan, 'frames': int(r['frames'])})

    for csv, label in [(ROOT.parent / 'classic' / 'results' / 'improved_full' / 'summary.csv', '改进 V2(全量)'),
                       (ROOT / 'results' / 'basicirstd_rdian_epoch15' / 'summary.csv', 'RDIAN (ep15)'),
                       (ROOT / 'results' / 'basicirstd_rdian' / 'summary.csv', 'RDIAN (ep40)')]:
        if csv.exists():
            df = pd.read_csv(csv)
            r = df.iloc[0]
            rows.append({'method': label, 'Pd_pixel': r['Pd_pixel'], 'Fa_1e-3': r['Fa_1e-3'],
                         'F1': r['F1'], 'Pd_target': r['Pd_target'], 'F1_target': r['F1_target'],
                         'frames': int(r['frames'])})
    return pd.DataFrame(rows)


def fig_compare(df: pd.DataFrame) -> None:
    # 统一口径：只用全量 8130 帧的方法（改进 V2 全量 / RDIAN ep15 / ep40）
    full = df[df['frames'] >= 8000].copy()
    order = ['改进 V2(全量)', 'RDIAN (ep15)', 'RDIAN (ep40)']
    full = full[full['method'].isin(order)].set_index('method').loc[order].reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    x = np.arange(len(full))
    w = 0.36

    ax = axes[0]
    ax.bar(x - w / 2, full['Pd_pixel'], w, label='像素级 Pd', color=C_TRAD)
    ax.bar(x + w / 2, full['F1'], w, label='像素级 F1', color=C_DEEP)
    ax.set_xticks(x)
    ax.set_xticklabels(full['method'])
    ax.set_ylim(0, 1.0)
    ax.set_title('(a) 像素级检测性能', fontsize=12)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    for i, (a, b) in enumerate(zip(full['Pd_pixel'], full['F1'])):
        ax.text(i - w / 2, a + 0.02, f'{a:.3f}', ha='center', fontsize=8)
        ax.text(i + w / 2, b + 0.02, f'{b:.3f}', ha='center', fontsize=8)

    ax = axes[1]
    ax.bar(x - w / 2, full['Pd_target'], w, label='目标级 Pd', color=C_TRAD)
    ax.bar(x + w / 2, full['F1_target'], w, label='目标级 F1', color=C_DEEP)
    ax.set_xticks(x)
    ax.set_xticklabels(full['method'])
    ax.set_ylim(0, 1.1)
    ax.set_title('(b) 目标级检测性能', fontsize=12)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    for i, (a, b) in enumerate(zip(full['Pd_target'], full['F1_target'])):
        ax.text(i - w / 2, a + 0.02, f'{a:.3f}', ha='center', fontsize=8)
        ax.text(i + w / 2, b + 0.02, f'{b:.3f}', ha='center', fontsize=8)

    ax = axes[2]
    bars = ax.bar(x, full['Fa_1e-3'], 0.5, color=['#54A24B' if 'RDIAN' in m else C_TRAD for m in full['method']])
    ax.set_xticks(x)
    ax.set_xticklabels(full['method'])
    ax.set_yscale('log')
    ax.set_ylabel('虚警率 Fa (×10$^{-3}$，对数轴)')
    ax.set_title('(c) 虚警率对比（越低越好）', fontsize=12)
    ax.grid(axis='y', alpha=0.3)
    for r, v in zip(bars, full['Fa_1e-3']):
        ax.text(r.get_x() + r.get_width() / 2, v * 1.15, f'{v:.3f}', ha='center', fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT / 'fig_method_compare.png', dpi=200)
    plt.close(fig)


def fig_tradeoff(df: pd.DataFrame) -> None:
    """Pd–F1 权衡散点：展示深度方法更靠“精确”，传统方法更靠“召回”。"""
    full = df[df['frames'] >= 8000]
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for _, r in full.iterrows():
        is_deep = 'RDIAN' in r['method']
        ax.scatter(r['Pd_target'], r['F1_target'], s=140,
                   color=C_DEEP if is_deep else C_TRAD, edgecolor='white', zorder=3)
        ax.annotate(r['method'], (r['Pd_target'], r['F1_target']),
                    textcoords='offset points', xytext=(8, -12), fontsize=10)
    ax.set_xlabel('目标级检出率 Pd')
    ax.set_ylabel('目标级 F1')
    ax.set_title('检出率–F1 权衡（8130 帧测试集）', fontsize=12)
    ax.grid(alpha=0.3)
    ax.set_xlim(0.94, 0.975)
    ax.set_ylim(0.45, 0.92)
    fig.tight_layout()
    fig.savefig(OUT / 'fig_pd_f1_tradeoff.png', dpi=200)
    plt.close(fig)


def fig_operating_curve() -> None:
    """召回–精度工作点曲线：候选数 K 从 1 到 50，标注 RDIAN 作为参照。"""
    import csv
    import glob

    data = []
    for p in glob.glob(str(ROOT.parent / 'classic' / 'results' / 'topk_sweep' / '*' / 'summary.csv')):
        r = next(csv.DictReader(open(p, encoding='utf-8-sig')))
        k = int(Path(p).parent.name.replace('topk', ''))
        data.append((k, float(r['Pd_target']), float(r['F1_target'])))
    data.sort()
    data.append((50, 0.958426, 0.515078))

    fig, ax = plt.subplots(figsize=(7.2, 5))
    ks = [d[0] for d in data]
    pds = [d[1] for d in data]
    f1s = [d[2] for d in data]
    ax.plot(pds, f1s, 'o-', color=C_TRAD, lw=2, ms=7, label='改进 V2（候选数 K 变化）')
    for k, pd_, f1 in data:
        ax.annotate(f'K={k}', (pd_, f1), textcoords='offset points',
                    xytext=(6, 7 if k != 50 else -14), fontsize=9)

    rdian = [(0.9664, 0.8666, 'RDIAN ep15'), (0.9657, 0.8415, 'RDIAN ep40')]
    for pd_, f1, name in rdian:
        ax.scatter(pd_, f1, s=130, color=C_DEEP, marker='*', zorder=4)
        ax.annotate(name, (pd_, f1), textcoords='offset points', xytext=(8, 2), fontsize=9)

    ax.set_xlabel('目标级检出率 Pd（召回）')
    ax.set_ylabel('目标级 F1')
    ax.set_title('改进 V2 的召回–F1 工作点曲线（8130 帧）', fontsize=12)
    ax.grid(alpha=0.3)
    ax.set_xlim(0.815, 0.978)
    ax.set_ylim(0.47, 0.90)
    ax.legend(loc='lower left')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_operating_curve.png', dpi=200)
    plt.close(fig)


def fig_baseline_compare() -> None:
    """基线 vs 改进 V2（600 帧子集，同一口径）。"""
    csv = ROOT.parent / 'classic' / 'results' / 'compare' / 'compare_metrics.csv'
    if not csv.exists():
        return
    df = pd.read_csv(csv)
    name_map = {'tophat': 'Top-hat', 'mpcm': 'MPCM', 'improved_final': '改进 V2'}
    df = df[df['method'].isin(name_map)].copy()
    df['name'] = df['method'].map(name_map)
    order = ['Top-hat', 'MPCM', '改进 V2']
    df = df.set_index('name').loc[order].reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(df))
    w = 0.36

    ax = axes[0]
    ax.bar(x - w / 2, df['Pd_pixel'], w, label='像素级 Pd', color=C_TRAD)
    ax.bar(x + w / 2, df['F1_pixel'], w, label='像素级 F1', color=C_DEEP)
    ax.set_xticks(x); ax.set_xticklabels(df['name'])
    ax.set_ylim(0, 1.05); ax.set_title('(a) 像素级检测性能（600 帧）', fontsize=12)
    ax.legend(); ax.grid(axis='y', alpha=0.3)
    for i, (a, b) in enumerate(zip(df['Pd_pixel'], df['F1_pixel'])):
        ax.text(i - w / 2, a + 0.02, f'{a:.3f}', ha='center', fontsize=9)
        ax.text(i + w / 2, b + 0.02, f'{b:.3f}', ha='center', fontsize=9)

    ax = axes[1]
    ax.bar(x, df['Fa_1e-3'], 0.5, color=['#B0B0B0', '#B0B0B0', '#54A24B'])
    ax.set_xticks(x); ax.set_xticklabels(df['name'])
    ax.set_yscale('log'); ax.set_ylabel('虚警率 Fa (×10$^{-3}$，对数轴)')
    ax.set_ylim(0.08, 6.0)
    ax.set_title('(b) 虚警率对比（越低越好）', fontsize=12); ax.grid(axis='y', alpha=0.3)
    for i, v in enumerate(df['Fa_1e-3']):
        ax.text(i, v * 1.15, f'{v:.3f}', ha='center', fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT / 'fig_baseline_compare.png', dpi=200)
    plt.close(fig)


def fig_fusion() -> None:
    """TRV 复核实验：τ 扫描曲线 + 方案对比。"""
    csv = ROOT / 'results' / 'fusion' / 'summary.csv'
    if not csv.exists():
        return
    df = pd.read_csv(csv)
    ver = df[df['config'].str.startswith('verify_tau')].copy()
    ver['tau'] = ver['config'].str.replace('verify_tau', '').astype(float)
    ver = ver.sort_values('tau')
    base = df[df['config'] == 'rdian'].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.3))

    ax = axes[0]
    ax.plot(ver['tau'], ver['F1_target'], 'o-', color=C_DEEP, lw=2, ms=6, label='目标级 F1')
    ax.plot(ver['tau'], ver['Pd_target'], 's--', color=C_TRAD, lw=1.6, ms=5, label='目标级 Pd')
    ax.axhline(base['F1_target'], color=C_DEEP, ls=':', lw=1.4,
               label=f"RDIAN 原始 F1={base['F1_target']:.3f}")
    ax.axhline(base['Pd_target'], color=C_TRAD, ls=':', lw=1.2)
    ax.set_xlabel('传统响应可信度阈值 τ')
    ax.set_ylabel('指标值')
    ax.set_title('(a) τ 扫描：F1 先升后降，Pd 单调下降', fontsize=12)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc='lower left')
    best = ver.loc[ver['F1_target'].idxmax()]
    ax.annotate(f"τ={best['tau']:.0f}\nF1={best['F1_target']:.3f}",
                (best['tau'], best['F1_target']), textcoords='offset points',
                xytext=(-52, 14), fontsize=9, color=C_RED,
                arrowprops=dict(arrowstyle='->', color=C_RED, lw=1.2))

    ax = axes[1]
    names, f1s, fas, colors = [], [], [], []
    for cfg, label, color in [('rdian', 'RDIAN\n(开源基线)', '#9E9E9E'),
                              ('verify_tau5', 'RDIAN\n+TRV τ=5', C_DEEP),
                              ('verify_tau6', 'RDIAN\n+TRV τ=6', C_GREEN)]:
        r = df[df['config'] == cfg]
        if r.empty:
            continue
        names.append(label); f1s.append(float(r.iloc[0]['F1_target']))
        fas.append(float(r.iloc[0]['Fa_1e-3'])); colors.append(color)
    x = np.arange(len(names))
    ax.bar(x, f1s, 0.5, color=colors)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel('目标级 F1'); ax.set_ylim(0.78, 0.93)
    ax.set_title('(b) 免训练复核带来的提升', fontsize=12)
    ax.grid(axis='y', alpha=0.3)
    for i, (f1, fa) in enumerate(zip(f1s, fas)):
        ax.text(i, f1 + 0.003, f'F1={f1:.4f}', ha='center', fontsize=10, fontweight='bold')
        ax.text(i, f1 + 0.017, f'Fa={fa:.4f}', ha='center', fontsize=8.5, color='#555555')

    fig.tight_layout()
    fig.savefig(OUT / 'fig_fusion.png', dpi=200)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df_loss, df_eval = parse_train_log()
    print(f'训练日志: {len(df_loss)} 个 epoch, {len(df_eval)} 次评测')
    fig_loss(df_loss, df_eval)

    df = load_summaries()
    print(df[['method', 'frames', 'F1', 'Pd_target', 'F1_target', 'Fa_1e-3']].to_string(index=False))
    fig_compare(df)
    fig_tradeoff(df)
    fig_operating_curve()
    fig_baseline_compare()
    fig_fusion()

    for p in sorted(OUT.glob('*.png')):
        print(f'生成: {p.relative_to(ROOT)}  ({p.stat().st_size / 1024:.0f} KB)')


if __name__ == '__main__':
    main()
