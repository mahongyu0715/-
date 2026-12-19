# -*- coding: utf-8 -*-
"""课程设计演示 GUI：红外弱小目标检测（Tkinter，简化版）。

最终配置（已固定，无需调参）：
    多尺度 MPCM（含 scale=1）+ Top-hat 融合 + 局部归一化（win=31）+ 自适应阈值 k=3.0
    + 自适应候选筛选（alpha=0.6，最多 50 个）
    全量测试集：目标级 Pd 0.9584、Fa 0.145×10⁻³、F1 0.3992

功能：
- 打开单张图片或序列文件夹（默认加载 IRDST test 序列）
- 选择方法：改进 V2（推荐）/ MPCM 基线 / Top-hat 基线
- 一键检测，左右对比原图与检测结果（红框=检测，绿圈=真值）
- 序列播放 / 暂停 / 逐帧
- 状态栏显示检测目标数、耗时、目标级 Pd / Fa
- 按钮：课程知识点演示图、打开 3000 帧检测视频

运行：
    python gui.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from algorithms import detect_mpcm, detect_top_hat  # noqa: E402
from improved import detect_improved  # noqa: E402
from metrics import detection_metrics, target_level_match  # noqa: E402
from video import annotate_frame  # noqa: E402

IMG_EXTS = {".png", ".bmp", ".jpg", ".jpeg", ".tif"}
METHODS = {
    "改进 V2（推荐）": lambda im: detect_improved(im, k=3.0, win=31, topk=50, alpha=0.6),
    "MPCM 基线": lambda im: detect_mpcm(im, scales=(1, 2, 3, 5), k=4.5, max_ratio=0.002),
    "Top-hat 基线": lambda im: detect_top_hat(im, se_size=5, k=4.5, max_ratio=0.002),
}


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("红外弱小目标检测演示 — 课程设计（第 2 题）")
        self.root.geometry("1360x780")
        self.root.configure(bg="#f4f4f4")

        self.method_var = tk.StringVar(value="改进 V2（推荐）")
        self.status_var = tk.StringVar(value="就绪")
        self.playing = False
        self.frames: list[Path] = []
        self.frame_idx = 0
        self.mask_dir: Path | None = None
        self.photo_left = None
        self.photo_right = None

        self._build_ui()
        self.root.after(400, self._load_default)

    def _build_ui(self):
        top = tk.Frame(self.root, bg="#f4f4f4", pady=6)
        top.pack(fill="x")

        tk.Button(top, text="打开图片", command=self.open_image, width=10).pack(side="left", padx=4)
        tk.Button(top, text="打开文件夹（序列）", command=self.open_folder, width=16).pack(side="left", padx=4)
        tk.Label(top, text="方法:", bg="#f4f4f4").pack(side="left", padx=(12, 2))
        ttk.Combobox(
            top, textvariable=self.method_var, values=list(METHODS), width=16, state="readonly"
        ).pack(side="left")
        tk.Button(
            top, text="检测", command=self.detect_current, width=8, bg="#1f6feb", fg="white"
        ).pack(side="left", padx=8)
        tk.Button(top, text="◀ 上一帧", command=self.prev_frame, width=8).pack(side="left", padx=2)
        tk.Button(top, text="下一帧 ▶", command=self.next_frame, width=8).pack(side="left", padx=2)
        self.play_btn = tk.Button(top, text="播放", command=self.toggle_play, width=8)
        self.play_btn.pack(side="left", padx=6)
        tk.Button(top, text="知识点演示图", command=self.show_course_points, width=12).pack(side="left", padx=6)
        tk.Button(top, text="打开 3000 帧视频", command=self.open_video, width=14).pack(side="left", padx=6)

        bottom = tk.Frame(self.root, bg="#e9e9e9")
        bottom.pack(fill="x", pady=2)
        tk.Label(
            bottom, textvariable=self.status_var, anchor="w", bg="#e9e9e9",
            font=("Microsoft YaHei", 10),
        ).pack(fill="x", padx=8, pady=2)
        tk.Label(
            bottom, text="左：原始图像    右：检测结果（红色方框=算法检测，绿色圆环=人工标注真值）",
            bg="#e9e9e9", fg="#555",
        ).pack(fill="x", padx=8)

        mid = tk.Frame(self.root, bg="#f4f4f4")
        mid.pack(fill="both", expand=True, padx=8)
        self.left_canvas = tk.Canvas(
            mid, bg="#222", width=620, height=560, highlightthickness=1, highlightbackground="#999"
        )
        self.left_canvas.pack(side="left", fill="both", expand=True, padx=(0, 4))
        self.right_canvas = tk.Canvas(
            mid, bg="#222", width=620, height=560, highlightthickness=1, highlightbackground="#999"
        )
        self.right_canvas.pack(side="left", fill="both", expand=True, padx=(4, 0))

    # ---------- 数据加载 ----------
    def _load_default(self):
        default_dir = ROOT.parent / "data" / "IRDST_real" / "images" / "test"
        if default_dir.exists():
            self.frames = sorted([p for p in default_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
            self.mask_dir = ROOT.parent / "data" / "IRDST_real" / "masks" / "test"
            self.frame_idx = 0
            self.status_var.set(f"已加载 IRDST 测试序列（{len(self.frames)} 帧），点击“检测”或“播放”查看")
            self.show_current()

    def open_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("图像", "*.png *.bmp *.jpg *.jpeg *.tif"), ("所有文件", "*.*")]
        )
        if not path:
            return
        self.frames = [Path(path)]
        self.frame_idx = 0
        self.mask_dir = None
        self._stop_play()
        self.detect_current()

    def open_folder(self):
        folder = filedialog.askdirectory(title="选择图像序列文件夹")
        if not folder:
            return
        d = Path(folder)
        self.frames = sorted([p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS])
        self.frame_idx = 0
        self.mask_dir = None
        for cand in [d.parent / "masks" / d.name, d.parent.parent / "masks" / d.name, d / "masks"]:
            if cand.exists():
                self.mask_dir = cand
                break
        self._stop_play()
        self.detect_current()

    def get_gt(self, img_path: Path, shape):
        if self.mask_dir is None:
            return None
        cand = self.mask_dir / img_path.name
        if not cand.exists():
            return None
        m = cv2.imread(str(cand), cv2.IMREAD_GRAYSCALE)
        if m is None:
            return None
        if m.shape != shape:
            m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        return (m > 0).astype(np.uint8) * 255

    # ---------- 检测与显示 ----------
    def detect_current(self):
        if not self.frames:
            messagebox.showwarning("提示", "请先打开图片或文件夹")
            return
        p = self.frames[self.frame_idx]
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            self.status_var.set(f"无法读取: {p}")
            return
        gt = self.get_gt(p, img.shape)
        method = self.method_var.get()
        fn = METHODS[method]
        t0 = time.perf_counter()
        det = fn(img)
        dt = (time.perf_counter() - t0) * 1000
        n, _, _, _ = cv2.connectedComponentsWithStats((det > 0).astype(np.uint8), 8)
        n_targets = max(0, n - 1)

        vis = annotate_frame(img, det_mask=det, gt_mask=gt, index=self.frame_idx + 1)
        self._show(self.left_canvas, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), "left")
        self._show(self.right_canvas, vis, "right")

        extra = ""
        if gt is not None:
            tg = target_level_match(det, gt)
            px = detection_metrics(det, gt)
            extra = f" | 目标级Pd={tg['Pd']:.2f} Fa={px['Fa_1e-3']:.3f}×10⁻³"
        self.status_var.set(
            f"帧 {self.frame_idx + 1}/{len(self.frames)}  {p.name}  |  {method}  "
            f"检测目标 {n_targets} 个  用时 {dt:.1f} ms{extra}"
        )

    def show_current(self):
        if self.frames:
            self.detect_current()

    def _show(self, canvas: tk.Canvas, bgr: np.ndarray, side: str):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        cw = canvas.winfo_width()
        ch = canvas.winfo_height()
        if cw <= 10 or ch <= 10:
            cw, ch = 620, 560
        scale = min(cw / w, ch / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        img = Image.fromarray(rgb).resize((nw, nh), Image.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        canvas.delete("all")
        canvas.create_image(cw // 2, ch // 2, image=photo, anchor="center")
        if side == "left":
            self.photo_left = photo
        else:
            self.photo_right = photo

    # ---------- 播放控制 ----------
    def toggle_play(self):
        if not self.frames:
            return
        if self.playing:
            self._stop_play()
        else:
            self.playing = True
            self.play_btn.configure(text="暂停")
            self._play_loop()

    def _stop_play(self):
        self.playing = False
        self.play_btn.configure(text="播放")

    def _play_loop(self):
        if not self.playing:
            return
        self.frame_idx = (self.frame_idx + 1) % len(self.frames)
        self.detect_current()
        self.root.after(120, self._play_loop)

    def next_frame(self):
        if self.frames:
            self.frame_idx = (self.frame_idx + 1) % len(self.frames)
            self.detect_current()

    def prev_frame(self):
        if self.frames:
            self.frame_idx = (self.frame_idx - 1) % len(self.frames)
            self.detect_current()

    # ---------- 外部功能 ----------
    def show_course_points(self):
        out = ROOT / "results" / "course_points"
        summary = out / "summary.png"
        if not summary.exists():
            subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "course_points_demo.py")],
                cwd=str(ROOT),
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        if summary.exists():
            os.startfile(str(summary))
        else:
            messagebox.showinfo("提示", "知识点演示图生成失败，请检查终端输出")

    def open_video(self):
        video = ROOT / "results" / "improved_full" / "detection_3000.mp4"
        if video.exists():
            os.startfile(str(video))
        else:
            messagebox.showinfo("提示", "视频不存在，请先运行 make_3000_video.py 生成")


def main():
    root = tk.Tk()
    App(root)
    if os.environ.get("IR_GUI_TOPMOST") == "1":
        root.attributes("-topmost", True)
    root.mainloop()


if __name__ == "__main__":
    main()
