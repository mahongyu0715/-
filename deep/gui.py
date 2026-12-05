# -*- coding: utf-8 -*-
"""BasicIRSTD 演示 GUI：红外弱小目标检测（PyTorch 深度模型）。

与传统方法 Demo 风格一致：顶部工具栏 + 左右对比画布 + 底部状态栏。

功能：
- 打开单张图片或序列文件夹（默认加载 datasets/IRDST-real 的 test 序列）
- 模型下拉框：RDIAN / 改进 V2 / MPCM / Top-hat（深度模型与传统方法同窗切换）
- 自动匹配权重 log/<dataset>/<model>_<epoch>.pth.tar，也可手动“选择权重”
- 二值化阈值固定 0.5，与 test.py / inference.py 的默认口径一致
- 一键检测，左右对比原图与检测结果（红框=检测，绿圈=真值）
- 序列播放 / 暂停 / 逐帧
- 状态栏显示目标数、耗时、目标级 PD、像素级 FA、mIoU、参数量

预处理与 dataset.py 完全一致（PIL 'I' 模式 + 数据集归一化 + 32 对齐 padding），
指标直接复用 metrics.py 的 PD_FA / mIoU，因此与 test.py 的结果口径相同。

运行：
    python gui.py
    python gui.py --model RDIAN --dataset IRDST-real --ckpt log/IRDST-real/RDIAN_40.pth.tar
"""
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import argparse
import re
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import torch
from PIL import Image, ImageTk

from metrics import PD_FA, mIoU
from net import Net
from utils import PadImg, get_img_norm_cfg

ROOT = Path(__file__).resolve().parent
IMG_EXTS = {'.png', '.bmp', '.jpg', '.jpeg', '.tif'}
# 深度模型二值化阈值：与 test.py / inference.py 的默认取值保持一致，界面不再提供调节
PIX_THRESHOLD = 0.5

# 传统方法源码目录（与深度模型共用同一界面，便于现场对比）
# 传统方法源码在项目根的 classic/src；保留绝对路径仅作兜底
_TRAD_CANDIDATES = [
    ROOT.parent / 'classic' / 'src',
    Path(r'D:\course-design\ir_small_target\classic\src'),
]
TRAD_SRC = next((p for p in _TRAD_CANDIDATES if p.exists()), _TRAD_CANDIDATES[-1])
TRAD_METHODS = {
    '改进 V2（传统）': 'detect_improved',
    'MPCM（传统）': 'detect_mpcm',
    'Top-hat（传统）': 'detect_top_hat',
}

# 只保留有可用权重的深度模型 + 三种传统方法
MODELS = ['RDIAN'] + list(TRAD_METHODS)


def find_ckpt(dataset: str, model: str):
    """在 log/<dataset>/ 里找 epoch 最大的 <model>_<epoch>.pth.tar。"""
    d = ROOT / 'log' / dataset
    if not d.exists():
        return None
    cands = list(d.glob(f'{model}_*.pth.tar'))
    if not cands:
        return None

    def epoch_of(p: Path) -> int:
        m = re.search(r'_(\d+)\.pth', p.name)
        return int(m.group(1)) if m else -1

    return max(cands, key=epoch_of)


def load_image(path: Path):
    """与 dataset.py 一致：PIL 'I' 模式读取 + float32。"""
    return np.array(Image.open(path).convert('I'), dtype=np.float32)


def load_mask(path: Path):
    """与 dataset.py 一致：mask / 255，多通道取第 0 通道。"""
    m = np.array(Image.open(path), dtype=np.float32) / 255.0
    if m.ndim > 2:
        m = m[:, :, 0]
    return (m > 0.5).astype(np.float32)


def load_traditional():
    """按文件路径加载传统方法模块，避免与本项目的 metrics/utils 重名冲突。"""
    import importlib.util

    mods = {}
    for name in ('algorithms', 'improved'):
        path = TRAD_SRC / f'{name}.py'
        spec = importlib.util.spec_from_file_location(f'_trad_{name}', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mods[name] = mod
    return mods


def default_video():
    """优先使用本项目的深度检测视频，其次用传统项目的检测视频。"""
    cands = [ROOT.parent / 'shared' / 'results' / 'basicirstd_rdian' / 'detection_3000.mp4',
             TRAD_SRC.parent / 'results' / 'improved_full' / 'detection_3000.mp4']
    for p in cands:
        if p.exists():
            return p
    return None


def to_display(gray: np.ndarray) -> np.ndarray:
    """浮点灰度图拉伸到 0~255 便于显示。"""
    lo, hi = float(gray.min()), float(gray.max())
    img = (gray - lo) / (hi - lo + 1e-6) * 255.0
    return img.astype(np.uint8)


def mask_boxes(mask: np.ndarray):
    n, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    return [(int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3]))
            for i in range(1, n)]


def annotate_frame(gray: np.ndarray, det_mask, gt_mask, index=None) -> np.ndarray:
    """原图叠加：GT=绿色圆环+十字，检测=红色方框+中心点。"""
    vis = cv2.cvtColor(to_display(gray), cv2.COLOR_GRAY2BGR)
    if gt_mask is not None:
        for (x, y, w, h) in mask_boxes(gt_mask):
            cx, cy = x + w // 2, y + h // 2
            cv2.circle(vis, (cx, cy), 9, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.line(vis, (cx - 7, cy), (cx + 7, cy), (0, 255, 0), 1, cv2.LINE_AA)
            cv2.line(vis, (cx, cy - 7), (cx, cy + 7), (0, 255, 0), 1, cv2.LINE_AA)
    det_boxes = mask_boxes(det_mask) if det_mask is not None else []
    for (x, y, w, h) in det_boxes:
        cx, cy = x + w // 2, y + h // 2
        cv2.rectangle(vis, (cx - 9, cy - 9), (cx + 9, cy + 9), (0, 0, 255), 1, cv2.LINE_AA)
        cv2.circle(vis, (cx, cy), 2, (0, 0, 255), -1, cv2.LINE_AA)
    if index is not None:
        cv2.putText(vis, f'frame={index}  det={len(det_boxes)}  GT=green  DET=red',
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return vis


class App:
    def __init__(self, root: tk.Tk, model='RDIAN', dataset='IRDST-real', ckpt=None, video=None):
        self.root = root
        self.root.title('红外弱小目标检测演示 — 传统方法 + 深度模型（统一界面）')
        self.root.geometry('1440x820')
        self.root.minsize(1360, 640)
        self.root.configure(bg='#f4f4f4')

        self.model_var = tk.StringVar(value=model)
        self.dataset = dataset
        self.status_var = tk.StringVar(value='就绪')
        self.k_var = tk.IntVar(value=50)
        self.trad_mods = None
        self.playing = False

        # 视频播放状态
        self.video_cap = None
        self.video_playing = False
        self.video_path = Path(video) if video else default_video()
        self.video_total = 0
        self.video_fps = 10.0
        self.frames: list[Path] = []
        self.frame_idx = 0
        self.mask_dir: Path | None = None
        self.photo_left = None
        self.photo_right = None
        self._cached_view = None

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_amp = self.device.type == 'cuda'
        self.net = None
        self.loaded_key = None
        self.ckpt_path = Path(ckpt) if ckpt else find_ckpt(dataset, model)
        self.img_norm_cfg = get_img_norm_cfg(dataset, str(ROOT / 'datasets'))

        self._build_ui()
        self._set_video_label()
        self.root.after(400, self._load_default)

    # ---------- 界面 ----------
    def _build_ui(self):
        top = tk.Frame(self.root, bg='#f4f4f4', pady=6)
        top.pack(fill='x')

        tk.Button(top, text='打开图片', command=self.open_image, width=9).pack(side='left', padx=4)
        tk.Button(top, text='打开文件夹（序列）', command=self.open_folder, width=16).pack(side='left', padx=4)
        tk.Label(top, text='模型:', bg='#f4f4f4').pack(side='left', padx=(12, 2))
        cb = ttk.Combobox(top, textvariable=self.model_var, values=MODELS, width=12, state='readonly')
        cb.pack(side='left')
        cb.bind('<<ComboboxSelected>>', lambda e: self._on_model_change())
        tk.Button(top, text='检测', command=self.detect_current, width=7, bg='#1f6feb', fg='white').pack(
            side='left', padx=8)
        tk.Button(top, text='◀ 上一帧', command=self.prev_frame, width=8).pack(side='left', padx=2)
        tk.Button(top, text='下一帧 ▶', command=self.next_frame, width=8).pack(side='left', padx=2)
        self.play_btn = tk.Button(top, text='播放', command=self.toggle_play, width=7)
        self.play_btn.pack(side='left', padx=6)

        # 视频控制放在第一行右侧，避免单开一行造成大片空白
        self.video_var = tk.StringVar(value='（未选择）')
        tk.Label(top, textvariable=self.video_var, bg='#f4f4f4', fg='#555',
                 anchor='e', width=18).pack(side='right', padx=(4, 8))
        tk.Button(top, text='↩ 返回图像', command=self.back_to_image, width=10).pack(
            side='right', padx=(3, 2))
        self.video_btn = tk.Button(top, text='▶ 播放视频', command=self.toggle_video, width=11,
                                   bg='#1e7b34', fg='white')
        self.video_btn.pack(side='right', padx=3)
        tk.Button(top, text='选择视频', command=self.choose_video, width=9).pack(side='right', padx=3)
        tk.Label(top, text='视频:', bg='#f4f4f4').pack(side='right', padx=(12, 2))

        row2 = tk.Frame(self.root, bg='#f4f4f4', pady=2)
        row2.pack(fill='x')
        tk.Label(row2, text='传统 K:', bg='#f4f4f4').pack(side='left', padx=(6, 2))
        self.k_spin = tk.Spinbox(row2, from_=1, to=50, width=4, textvariable=self.k_var)
        self.k_spin.pack(side='left')
        self.k_hint = tk.Label(row2, text='(改进V2每帧候选数)', bg='#f4f4f4', fg='#777')
        self.k_hint.pack(side='left', padx=(2, 8))
        tk.Button(row2, text='选择权重', command=self.choose_ckpt, width=10).pack(side='left', padx=6)
        tk.Button(row2, text='重新加载', command=self.reload_model, width=10).pack(side='left', padx=4)
        self.ckpt_var = tk.StringVar(value=str(self.ckpt_path) if self.ckpt_path else '（未找到权重）')
        tk.Label(row2, textvariable=self.ckpt_var, bg='#f4f4f4', fg='#555', anchor='w').pack(
            side='left', padx=8, fill='x', expand=True)

        bottom = tk.Frame(self.root, bg='#e9e9e9')
        bottom.pack(fill='x', pady=2)
        tk.Label(bottom, textvariable=self.status_var, anchor='w', bg='#e9e9e9',
                 font=('Microsoft YaHei', 10), justify='left').pack(fill='x', padx=8, pady=2)
        tk.Label(bottom, text='左：原始图像    右：检测结果（红色方框=算法检测，绿色圆环=人工标注真值）',
                 bg='#e9e9e9', fg='#555', anchor='w').pack(fill='x', padx=8)

        mid = tk.Frame(self.root, bg='#f4f4f4')
        mid.pack(fill='both', expand=True, padx=8, pady=(2, 4))
        self.left_canvas = tk.Canvas(mid, bg='#222', width=670, height=600,
                                     highlightthickness=1, highlightbackground='#999')
        self.left_canvas.pack(side='left', fill='both', expand=True, padx=(0, 4))
        self.right_canvas = tk.Canvas(mid, bg='#222', width=670, height=600,
                                      highlightthickness=1, highlightbackground='#999')
        self.right_canvas.pack(side='left', fill='both', expand=True, padx=(4, 0))
        self._sync_k_state()

    # ---------- 数据加载 ----------
    def _load_default(self):
        default_dir = ROOT / 'datasets' / self.dataset / 'images' / 'test'
        if not default_dir.exists():
            default_dir = ROOT / 'datasets' / self.dataset / 'images'
        if default_dir.exists():
            self.frames = sorted([p for p in default_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
            mask_dir = ROOT / 'datasets' / self.dataset / 'masks' / default_dir.name
            self.mask_dir = mask_dir if mask_dir.exists() else None
            self.frame_idx = 0
            self.status_var.set(f'已加载 {self.dataset}（{len(self.frames)} 帧），点击“检测”或“播放”查看')
            self.detect_current()
        else:
            self.status_var.set(f'未找到默认数据目录 datasets/{self.dataset}，请点击“打开图片/文件夹”')

    def open_image(self):
        path = filedialog.askopenfilename(
            filetypes=[('图像', '*.png *.bmp *.jpg *.jpeg *.tif'), ('所有文件', '*.*')])
        if not path:
            return
        self.frames = [Path(path)]
        self.frame_idx = 0
        self.mask_dir = None
        self._stop_play()
        self.detect_current()

    def open_folder(self):
        folder = filedialog.askdirectory(title='选择图像序列文件夹')
        if not folder:
            return
        d = Path(folder)
        self.frames = sorted([p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS])
        self.frame_idx = 0
        self.mask_dir = None
        for cand in [d.parent / 'masks' / d.name, d.parent.parent / 'masks' / d.name, d / 'masks']:
            if cand.exists():
                self.mask_dir = cand
                break
        self._stop_play()
        self.detect_current()

    def get_gt(self, img_path: Path):
        if self.mask_dir is None:
            return None
        cand = self.mask_dir / img_path.name
        if not cand.exists():
            return None
        return load_mask(cand)

    # ---------- 模型 ----------
    def _on_model_change(self):
        if self.model_var.get() in TRAD_METHODS:
            self.ckpt_var.set('（传统方法，无需权重）')
            self._sync_k_state()
            self.detect_current()
            return
        self.ckpt_path = find_ckpt(self.dataset, self.model_var.get())
        self.ckpt_var.set(str(self.ckpt_path) if self.ckpt_path else '（未找到权重）')
        self.net = None
        self.loaded_key = None
        self._sync_k_state()
        self.detect_current()

    def _sync_k_state(self):
        """「传统 K」只对传统方法有效，切到深度模型时置灰，避免误解为可调参数。"""
        enabled = self.model_var.get() in TRAD_METHODS
        self.k_spin.configure(state='normal' if enabled else 'disabled')
        self.k_hint.configure(fg='#777' if enabled else '#bbb')

    def _ensure_model(self) -> bool:
        model = self.model_var.get()
        if model in TRAD_METHODS:
            return True
        key = (model, str(self.ckpt_path))
        if self.net is not None and self.loaded_key == key:
            return True
        if self.ckpt_path is None or not self.ckpt_path.exists():
            self.status_var.set(f'未找到 {model} 的权重，请先训练或点击“选择权重”')
            messagebox.showerror(
                '缺少权重',
                f'找不到 {model} 的权重文件。\n\n'
                f'请先训练：python train.py --model_names {model} --dataset_names {self.dataset}\n'
                f'或点击“选择权重”指定 .pth.tar 文件。')
            return False
        self.status_var.set(f'正在加载 {model} …')
        self.root.update_idletasks()
        try:
            net = Net(model_name=model, mode='test')
            ckpt = torch.load(str(self.ckpt_path), map_location='cpu')
            state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
            net.load_state_dict(state)
        except Exception as exc:
            messagebox.showerror('加载失败', f'{model} 权重加载失败：\n{exc}')
            self.status_var.set(f'{model} 加载失败')
            return False
        net.eval().to(self.device)
        self.net = net
        self.loaded_key = key
        self.epoch = ckpt.get('epoch', '?') if isinstance(ckpt, dict) else '?'
        return True

    def reload_model(self):
        self.net = None
        self.loaded_key = None
        self.detect_current()

    def choose_ckpt(self):
        path = filedialog.askopenfilename(
            title='选择权重 (.pth.tar)',
            initialdir=str(ROOT / 'log'),
            filetypes=[('PyTorch checkpoint', '*.pth.tar *.pth'), ('所有文件', '*.*')])
        if not path:
            return
        self.ckpt_path = Path(path)
        self.ckpt_var.set(str(self.ckpt_path))
        self.net = None
        self.loaded_key = None
        self.detect_current()

    # ---------- 检测 ----------
    def _infer(self, gray: np.ndarray):
        h, w = gray.shape
        img = (gray - self.img_norm_cfg['mean']) / self.img_norm_cfg['std']
        img = PadImg(img)
        tensor = torch.from_numpy(np.ascontiguousarray(img))[None, None].to(self.device)
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=self.use_amp):
            pred = self.net(tensor)
        if isinstance(pred, (list, tuple)):
            pred = pred[0]
        prob = pred[0, 0, :h, :w].float().cpu().numpy()
        return (prob > PIX_THRESHOLD).astype(np.float32)

    def _infer_traditional(self, gray: np.ndarray, method: str):
        """传统方法：输入统一转 uint8，参数与传统项目 gui.py 保持一致。"""
        if self.trad_mods is None:
            self.status_var.set('正在加载传统方法…')
            self.root.update_idletasks()
            self.trad_mods = load_traditional()
        u8 = np.clip(gray, 0, 255).astype(np.uint8)
        if method == '改进 V2（传统）':
            det = self.trad_mods['improved'].detect_improved(
                u8, k=3.0, win=31, topk=int(self.k_var.get()), alpha=0.6)
        elif method == 'MPCM（传统）':
            det = self.trad_mods['algorithms'].detect_mpcm(
                u8, scales=(1, 2, 3, 5), k=4.5, max_ratio=0.002)
        else:
            det = self.trad_mods['algorithms'].detect_top_hat(
                u8, se_size=5, k=4.5, max_ratio=0.002)
        return (det > 0).astype(np.float32)

    def detect_current(self):
        if not self.frames:
            messagebox.showwarning('提示', '请先打开图片或文件夹')
            return
        if not self._ensure_model():
            return
        method = self.model_var.get()
        p = self.frames[self.frame_idx]
        try:
            gray = load_image(p)
        except Exception as exc:
            self.status_var.set(f'无法读取 {p.name}: {exc}')
            return
        gt = self.get_gt(p)

        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if method in TRAD_METHODS:
            det = self._infer_traditional(gray, method)
            info = method + ('  K=%d' % int(self.k_var.get()) if method.startswith('改进') else '')
            tag = 'CPU'
        else:
            det = self._infer(gray)
            info = f'{method}  epoch {self.epoch}  阈值 {PIX_THRESHOLD:.2f}'
            tag = f'{sum(p_.numel() for p_ in self.net.parameters()) / 1e6:.3f}M {self.device.type}'
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000

        vis = annotate_frame(gray, det, gt, index=self.frame_idx + 1)
        left_bgr = cv2.cvtColor(to_display(gray), cv2.COLOR_GRAY2BGR)
        self._show(self.left_canvas, left_bgr, 'left')
        self._show(self.right_canvas, vis, 'right')

        n_det = max(0, cv2.connectedComponents((det > 0).astype(np.uint8), 8)[0] - 1)
        extra = ''
        if gt is not None:
            pred_t = torch.from_numpy(det)[None, None]
            gt_t = torch.from_numpy(gt)[None, None]
            pd_fa = PD_FA()
            # PD_FA.get() 内部对 size 做 tensor 运算，这里保持与 test.py 一致传 tensor
            pd_fa.update(pred_t[0, 0], gt_t[0, 0],
                         [torch.tensor(gray.shape[0]), torch.tensor(gray.shape[1])])
            pd, fa = pd_fa.get()
            iou = mIoU()
            iou.update(pred_t, gt_t)
            _, miou = iou.get()
            extra = f'  |  目标级PD={pd:.3f}  FA={fa:.2e}  mIoU={miou:.3f}'
        self.status_var.set(
            f'帧 {self.frame_idx + 1}/{len(self.frames)}  {p.name}  |  {info}  ({tag})'
            f'  |  检测 {n_det} 个  用时 {dt:.1f} ms{extra}')
        # 缓存当前图像模式的画面，从视频返回时直接复用，避免重复推理造成卡顿
        self._cached_view = (left_bgr, vis, self.status_var.get())

    def _show(self, canvas: tk.Canvas, bgr: np.ndarray, side: str):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        if cw <= 10 or ch <= 10:
            cw, ch = 670, 600
        scale = min(cw / w, ch / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        photo = ImageTk.PhotoImage(Image.fromarray(rgb).resize((nw, nh), Image.LANCZOS))
        canvas.delete('all')
        canvas.create_image(cw // 2, ch // 2, image=photo, anchor='center')
        if side == 'left':
            self.photo_left = photo
        else:
            self.photo_right = photo

    # ---------- 视频播放 ----------
    def _set_video_label(self):
        """顶部只放短文件名，过长时中间省略，避免把工具栏撑宽。"""
        name = self.video_path.name if self.video_path else '（未选择）'
        self.video_var.set(name if len(name) <= 20 else name[:11] + '…' + name[-8:])

    def choose_video(self):
        init = str(self.video_path.parent) if self.video_path else str(ROOT)
        path = filedialog.askopenfilename(
            title='选择检测结果视频',
            initialdir=init,
            filetypes=[('视频', '*.mp4 *.avi *.mov'), ('所有文件', '*.*')])
        if not path:
            return
        self.stop_video()
        self.video_path = Path(path)
        self._set_video_label()
        self.status_var.set(f'已选择视频：{self.video_path.name}，点击“播放视频”开始')

    def _open_video(self) -> bool:
        if self.video_path is None or not self.video_path.exists():
            self.status_var.set('未找到视频文件，请先点击“选择视频”')
            return False
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            self.status_var.set(f'无法打开视频：{self.video_path.name}')
            return False
        self.video_cap = cap
        self.video_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.video_fps = fps if 1 <= fps <= 60 else 10.0
        self.video_idx = 0
        return True

    def toggle_video(self):
        if self.video_playing:
            self.video_playing = False
            self.video_btn.configure(text='▶ 播放视频')
            self.status_var.set('视频已暂停')
            return
        if self.video_cap is None and not self._open_video():
            return
        self._stop_play()
        self.video_playing = True
        self.video_btn.configure(text='⏸ 暂停视频')
        self._set_video_label()
        self._video_loop()

    def stop_video(self):
        """暂停播放并释放句柄；若正处于全屏视频模式则恢复右侧画布（不重绘）。"""
        self.video_playing = False
        if self.video_cap is not None:
            self.video_cap.release()
            self.video_cap = None
        self.video_btn.configure(text='▶ 播放视频')
        if getattr(self, '_video_mode', False):
            self._video_mode = False
            self.right_canvas.pack(side='left', fill='both', expand=True, padx=(4, 0))

    def back_to_image(self):
        """退出视频播放，回到图像模式；直接重绘缓存的检测画面，不重新推理。"""
        self.stop_video()
        self.root.update_idletasks()
        if self._cached_view is not None:
            left_bgr, right_bgr, status = self._cached_view
            self._show(self.left_canvas, left_bgr, 'left')
            self._show(self.right_canvas, right_bgr, 'right')
            self.status_var.set(status)
            return
        if self.frames:
            self.detect_current()
        else:
            self.status_var.set('已返回图像模式（当前没有加载图像）')

    def _video_loop(self):
        if not self.video_playing or self.video_cap is None:
            return
        ok, frame = self.video_cap.read()
        if not ok:
            self.back_to_image()
            self.status_var.set('视频播放结束，已返回图像模式')
            return
        self.video_idx += 1
        if not getattr(self, '_video_mode', False):
            self._video_mode = True
            self.right_canvas.pack_forget()
        vis = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = vis.shape[:2]
        cw, ch = self.left_canvas.winfo_width(), self.left_canvas.winfo_height()
        if cw <= 10 or ch <= 10:
            cw, ch = 1340, 600
        scale = min(cw / w, ch / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        photo = ImageTk.PhotoImage(Image.fromarray(vis).resize((nw, nh), Image.LANCZOS))
        self.left_canvas.delete('all')
        self.left_canvas.create_image(cw // 2, ch // 2, image=photo, anchor='center')
        self.photo_left = photo
        self.right_canvas.delete('all')
        self.status_var.set(
            f'视频播放中：{self.video_path.name}  第 {self.video_idx}/{self.video_total} 帧'
            f'  （{self.video_fps:.0f} fps，看完点“↩ 返回图像”回到检测界面）')
        self.root.after(max(20, int(1000 / self.video_fps)), self._video_loop)

    # ---------- 播放 ----------
    def toggle_play(self):
        if not self.frames:
            return
        if self.playing:
            self._stop_play()
        else:
            self.playing = True
            self.play_btn.configure(text='暂停')
            self._play_loop()

    def _stop_play(self):
        self.playing = False
        self.play_btn.configure(text='播放')

    def _play_loop(self):
        if not self.playing:
            return
        self.frame_idx = (self.frame_idx + 1) % len(self.frames)
        self.detect_current()
        self.root.after(80, self._play_loop)

    def next_frame(self):
        if self.frames:
            self.frame_idx = (self.frame_idx + 1) % len(self.frames)
            self.detect_current()

    def prev_frame(self):
        if self.frames:
            self.frame_idx = (self.frame_idx - 1) % len(self.frames)
            self.detect_current()


def main():
    parser = argparse.ArgumentParser(description='BasicIRSTD 演示 GUI')
    parser.add_argument('--model', default='RDIAN', choices=MODELS,
                        help='深度模型或传统方法')
    parser.add_argument('--dataset', default='IRDST-real',
                        help="dataset_name: 'IRDST-real', 'NUAA-SIRST', 'NUDT-SIRST', 'IRSTD-1K' ...")
    parser.add_argument('--ckpt', default=None, help='权重路径，默认自动匹配 log/<dataset>/<model>_*.pth.tar')
    parser.add_argument('--k', type=int, default=50,
                        help='改进 V2 每帧候选数（仅传统方法使用，默认 50）')
    parser.add_argument('--video', default=None, help='默认播放的检测视频路径')
    args = parser.parse_args()

    root = tk.Tk()
    app = App(root, model=args.model, dataset=args.dataset, ckpt=args.ckpt, video=args.video)
    app.k_var.set(args.k)
    app._set_video_label()
    if os.environ.get('IR_GUI_TOPMOST') == '1':
        root.attributes('-topmost', True)

    if os.environ.get('IR_GUI_SELFTEST') == '1':
        def _selftest():
            app.detect_current()
            print('SELFTEST STATUS:', app.status_var.get())
            root.destroy()

        root.after(1500, _selftest)

    if os.environ.get('IR_GUI_VIDEOTEST') == '1':
        def _videotest():
            app.toggle_video()
            root.after(1200, lambda: (print('VIDEOTEST STATUS:', app.status_var.get()),
                                      app.back_to_image(), root.after(800, _backdone)))

        def _backdone():
            print('BACKTEST STATUS:', app.status_var.get(),
                  '| right_canvas visible =', bool(app.right_canvas.winfo_manager()))
            root.destroy()

        root.after(800, _videotest)

    root.mainloop()


if __name__ == '__main__':
    main()
