# -*- coding: utf-8 -*-
"""融合实验：传统响应引导的 RDIAN 复核（本组在深度支线上的改进）。

思路
----
RDIAN 精度高但仍有约 0.5 个/帧的误报；改进 V2 召回高但误报多。
本实验用改进 V2 的归一化响应图 C（MPCM ⊕ Top-hat 后局部归一化）给
RDIAN 的每个检出连通域打一个"传统可信度分" score = max C，
再按阈值 τ 过滤：score >= τ 的检出才保留。

同时对比"并集融合"（传统候选 ∪ RDIAN 检出）与"交集融合"。

评估口径与 eval_basicirstd_masks.py 完全一致（目标级匹配距离 4 像素）。

用法：
    python scripts/fusion_experiment.py --workers 8
输出：
    results/fusion/summary.csv
    results/fusion/frames_<config>.csv（逐帧，可选）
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
sys.path.insert(0, str(ROOT.parent / 'classic' / 'src'))

from improved import detect_improved, local_normalize, mpcm_response, top_hat_response  # noqa: E402

IMG_EXTS = {'.png', '.bmp', '.jpg', '.jpeg', '.tif'}

# 复核实用的 τ 序列（C 为局部标准化响应，目标典型值 5~30）
TAUS = [-1e9, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0]


def _centroids(mask: np.ndarray, min_area: int = 1):
    n, lab, stats, cents = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    idx = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    if not idx:
        return np.zeros((0, 2), np.float32), np.zeros(0, np.int32), lab
    return np.asarray(cents[idx], np.float32), np.asarray(idx, np.int32), lab


def _match(comp_centers: np.ndarray, gt_centers: np.ndarray, dist: float = 4.0):
    """返回每个预测连通域是否命中（1:1 贪心匹配）。"""
    is_tp = np.zeros(len(comp_centers), bool)
    used = set()
    for i, c in enumerate(comp_centers):
        best, best_d = -1, dist + 1e-6
        for j, g in enumerate(gt_centers):
            if j in used:
                continue
            d = float(np.linalg.norm(c - g))
            if d < best_d:
                best_d, best = d, j
        if best >= 0:
            is_tp[i] = True
            used.add(best)
    return is_tp


def eval_frame(task):
    img_path, mask_path, pred_path, taus = task
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    rd = cv2.imread(str(pred_path), cv2.IMREAD_GRAYSCALE)
    if img is None or gt is None or rd is None:
        return None

    # 传统归一化响应 C（与改进 V2 完全一致）
    resp = mpcm_response(img, scales=(1, 2, 3, 5))
    resp = np.maximum(resp, top_hat_response(img, se_size=9))
    C = local_normalize(resp, win=31)

    rd_bin = (rd > 0).astype(np.uint8)
    rd_centers, rd_labels, rd_lab = _centroids(rd_bin)
    gt_centers, _, _ = _centroids(gt)
    is_tp = _match(rd_centers, gt_centers)

    # 每个连通域的传统可信度分
    scores = np.array([C[rd_lab == li].max() if np.any(rd_lab == li) else -1e9
                       for li in rd_labels], np.float32)

    n_gt = len(gt_centers)
    gt_bin = (gt > 0).astype(np.uint8)
    total_px = gt.size

    # 传统方法候选（用于并集/交集）
    trad = detect_improved(img, k=3.0, win=31, topk=50, alpha=0.6) > 0
    trad_centers, _, _ = _centroids(trad.astype(np.uint8))
    trad_tp = _match(trad_centers, gt_centers)

    rows = []

    def add_row(name, keep_mask):
        tp = int(np.sum(is_tp & keep_mask))
        fp = int(np.sum(~is_tp & keep_mask))
        fn = max(0, n_gt - tp)
        pd_t = tp / n_gt if n_gt else 0.0
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        f1_t = 2 * prec * pd_t / (prec + pd_t) if (prec + pd_t) else 0.0
        rows.append({'config': name, 'TP': tp, 'FP': fp, 'FN': fn, 'N_gt': n_gt,
                     'Pd_target': pd_t, 'F1_target': f1_t})

    for tau in taus:
        keep = scores >= tau
        name = 'rdian' if tau <= -1e8 else f'verify_tau{tau:g}'
        add_row(name, keep)

    # 并集：RDIAN（全部）+ 传统候选
    tp_u = int(np.sum(is_tp))
    fp_u = int(np.sum(~is_tp))
    # 传统候选中未被 RDIAN 命中的部分，按是否命中 GT 计入
    for i, c in enumerate(trad_centers):
        if len(rd_centers) and np.min(np.linalg.norm(rd_centers - c, axis=1)) <= 2.0:
            continue
        if trad_tp[i]:
            tp_u += 1
        else:
            fp_u += 1
    fn_u = max(0, n_gt - tp_u)
    pd_u = tp_u / n_gt if n_gt else 0.0
    pr_u = tp_u / (tp_u + fp_u) if (tp_u + fp_u) else 0.0
    rows.append({'config': 'union_trad', 'TP': tp_u, 'FP': fp_u, 'FN': fn_u, 'N_gt': n_gt,
                 'Pd_target': pd_u,
                 'F1_target': 2 * pr_u * pd_u / (pr_u + pd_u) if (pr_u + pd_u) else 0.0})

    # 像素级：对每个配置重算（用标签图快速合成）
    out = []
    for row in rows:
        name = row['config']
        if name.startswith('verify') or name == 'rdian':
            tau = -1e9 if name == 'rdian' else float(name.replace('verify_tau', ''))
            keep = scores >= tau
            m = np.isin(rd_lab, rd_labels[keep]).astype(np.uint8)
        else:
            m = np.maximum(rd_bin, trad.astype(np.uint8))
        tp_px = int(np.sum((m == 1) & (gt_bin == 1)))
        fp_px = int(np.sum((m == 1) & (gt_bin == 0)))
        fn_px = int(np.sum((m == 0) & (gt_bin == 1)))
        pd_px = tp_px / (tp_px + fn_px) if (tp_px + fn_px) else 0.0
        prec_px = tp_px / (tp_px + fp_px) if (tp_px + fp_px) else 0.0
        row.update({'Pd_pixel': pd_px, 'Fa_1e-3': fp_px / total_px * 1e3,
                    'F1_pixel': 2 * prec_px * pd_px / (prec_px + pd_px) if (prec_px + pd_px) else 0.0})
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(ROOT.parent / 'data' / 'IRDST_real'))
    ap.add_argument('--split', default='test')
    ap.add_argument('--pred-dir',
                    default=str(ROOT.parent / 'deep' / 'results' / 'IRDST-real' / 'RDIAN'))
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--frames', type=int, default=0)
    ap.add_argument('--out', default=str(ROOT / 'results' / 'fusion'))
    args = ap.parse_args()

    data = Path(args.data)
    img_dir, mask_dir, pred_dir = data / 'images' / args.split, data / 'masks' / args.split, Path(args.pred_dir)
    gts = sorted(p for p in mask_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    if args.frames > 0:
        gts = gts[: args.frames]

    tasks = []
    for gt in gts:
        img = img_dir / gt.name
        pred = pred_dir / f"{args.split}_{gt.stem}.png"
        if img.exists() and pred.exists():
            tasks.append((str(img), str(gt), str(pred), TAUS))
    print(f'融合实验: {len(tasks)} 帧, workers={args.workers}', flush=True)

    t0 = time.time()
    agg = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, rows in enumerate(ex.map(eval_frame, tasks, chunksize=16)):
            if rows is None:
                continue
            for r in rows:
                a = agg.setdefault(r['config'], {'TP': 0, 'FP': 0, 'FN': 0, 'N_gt': 0,
                                                 'Pd_target': 0.0, 'F1_target': 0.0,
                                                 'Pd_pixel': 0.0, 'Fa_1e-3': 0.0, 'F1_pixel': 0.0,
                                                 'frames': 0})
                for k in ('TP', 'FP', 'FN', 'N_gt'):
                    a[k] += r[k]
                for k in ('Pd_target', 'F1_target', 'Pd_pixel', 'Fa_1e-3', 'F1_pixel'):
                    a[k] += r[k]
                a['frames'] += 1
            if (i + 1) % 2000 == 0:
                print(f'  已处理 {i + 1}/{len(tasks)} 帧, 用时 {time.time() - t0:.0f}s', flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, a in agg.items():
        n = a['frames']
        rows.append({'config': name, 'frames': n,
                     'Pd_pixel': a['Pd_pixel'] / n, 'Fa_1e-3': a['Fa_1e-3'] / n,
                     'F1_pixel': a['F1_pixel'] / n,
                     'Pd_target': a['Pd_target'] / n, 'F1_target': a['F1_target'] / n,
                     'TP': a['TP'], 'FP': a['FP'], 'N_gt': a['N_gt'],
                     'Precision_pooled': a['TP'] / max(1, a['TP'] + a['FP'])})
    rows.sort(key=lambda r: r['config'])
    with (out / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print('\n配置              目标级Pd  目标级F1  像素Pd   像素F1   Fa×1e-3  汇总精度')
    for r in rows:
        print(f"{r['config']:<18} {r['Pd_target']:.4f}   {r['F1_target']:.4f}   "
              f"{r['Pd_pixel']:.4f}  {r['F1_pixel']:.4f}  {r['Fa_1e-3']:.4f}   {r['Precision_pooled']:.3f}")
    print(f'\n结果已写入: {out / "summary.csv"}  总用时 {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
