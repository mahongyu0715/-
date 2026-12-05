# -*- coding: utf-8 -*-
"""课程设计演示 GUI：红外弱小目标检测（传统方法 + 深度 RDIAN 对比）。

与传统方法 Demo（gui.py）风格一致，额外集成了深度学习模型 RDIAN
（TGRS 2023，IRDST 数据集原论文方法，BasicIRSTD 工具箱实现）。

功能：
- 打开单张图片或序列文件夹（默认加载 IRDST test 序列）
- 方法下拉框：RDIAN（深度）/ 改进 V2（传统）/ MPCM 基线 / Top-hat 基线
- 深度阈值滑块（0.1~0.9，默认 0.5）
- 一键检测，左右对比原图与检测结果（红框=检测，绿圈=真值）
- 序列播放 / 暂停 / 逐帧
- 状态栏显示目标数、耗时、目标级 Pd / Fa
- 按钮：打开 RDIAN 3000 帧视频、打开传统方法视频

运行：
    & 'D:\\sdxx\\anaconda3\\python.exe' gui_deep.py
"""
from __future__ import annotations

import os
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent
BASICIRSTD = ROOT / "BasicIRSTD"
DEFAULT_CKPT = BASICIRSTD / "log" / "IRDST-real" / "RDIAN_40.pth.tar"

# RDIAN 使用 BasicIRSTD 的模型定义（net.Net 是模型工厂）
sys.path.insert(0, str(BASICIRSTD))
import torch  # noqa: E402
from net import Net  # noqa: E402

# 传统方法与本文件的指标定义都来自 ir_small_target/src
sys.path.insert(0, str(ROOT / "src"))
from algorithms import detect_mpcm, detect_top_hat  # noqa: E402
from improved import detect_improved  # noqa: E402
from metrics import detection_metrics, target_level_match  # noqa: E402
from video import annotate_frame  # noqa: E402

IMG_EXTS = {".png", ".bmp", ".jpg", ".jpeg", ".tif"}

# IRDST-real 的归一化参数（utils.get_img_norm_cfg 中已统计好的固定值）
IRDST_MEAN = 101.54053497314453
IRDST_STD = 56.49856185913086

TRADITIONAL = {
    "改进 V2（传统）": lambda im: detect_improved(im, k=3.0, win=31, topk=50, alpha=0.6),
    "MPCM 基线": lambda im: detect_mpcm(im, scales=(1, 2, 3, 5), k=4.5, max_ratio=0.002),
    "Top-hat 基线": lambda im: detect_top_hat(im, se_size=5, k=4.5, max_ratio=0.002),
}
METHODS = ["RDIAN（深度）"] + list(TRADITIONAL)


class App:
    def __init__(self, root: tk.Tk, ckpt_path: Path = DEFAULT_CKPT):
        self.root = root
        self.root.title("红外弱小目标检测演示 — 传统方法 vs 深度 RDIAN（课程设计 第 2 题）")
        self.root.geometry("1420x820")
        self.root.configure(bg="#f4f4f4")

        self.method_var = tk.StringVar(value="RDIAN（深度）")
        self.status_var = tk.StringVar(value="就绪")
        self.threshold_var = tk.DoubleVar(value=0.5)
        self.playing = False
        self.frames: list[Path] = []
        self.frame_idx = 0
        self.mask_dir: Path | None = None
        self.photo_left = None
        self.photo_right = None

        self.ckpt_path = Path(ckpt_path)
        self.rdian = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = self.device.type == "cuda"

        self._build_ui()
        self.root.after(400, self._load_default)

    # ---------- 界面 ----------
    def _build_ui(self):
        top = tk.Frame(self.root, bg="#f4f4f4", pady=6)
        top.pack(fill="x")

        tk.Button(top, text="打开图片", command=self.open_image, width=9).pack(side="left", padx=4)
        tk.Button(top, text="打开文件夹（序列）", command=self.open_folder, width=16).pack(side="left", padx=4)
        tk.Label(top, text="方法:", bg="#f4f4f4").pack(side="left", padx=(12, 2))
        ttk.Combobox(
            top, textvariable=self.method_var, values=METHODS, width=15, state="readonly"
        ).pack(side="left")
        tk.Button(
            top, text="检测", command=self.detect_current, width=7, bg="#1f6feb", fg="white"
        ).pack(side="left", padx=8)
        tk.Button(top, text="◀ 上一帧", command=self.prev_frame, width=8).pack(side="left", padx=2)
        tk.Button(top, text="下一帧 ▶", command=self.next_frame, width=8).pack(side="left", padx=2)
        self.play_btn = tk.Button(top, text="播放", command=self.toggle_play, width=7)
        self.play_btn.pack(side="left", padx=6)

        row2 = tk.Frame(self.root, bg="#f4f4f4", pady=2)
        row2.pack(fill="x")
        tk.Label(row2, text="RDIAN 阈值:", bg="#f4f4f4").pack(side="left", padx=(6, 2))
        tk.Scale(
            row2, variable=self.threshold_var, from_=0.10, to=0.90, resolution=0.05,
            orient="horizontal", length=200, bg="#f4f4f4", showvalue=True,
        ).pack(side="left")
        tk.Button(row2, text="RDIAN 3000帧视频", command=self.open_deep_video, width=16).pack(side="left", padx=8)
        tk.Button(row2, text="传统方法 3000帧视频", command=self.open_trad_video, width=18).pack(side="left", padx=4)
        tk.Button(row2, text="重新加载权重", command=self.reload_model, width=12).pack(side="left", padx=8)

        bottom = tk.Frame(self.root, bg="#e9e9e9")
        bottom.pack(fill="x", pady=2)
        tk.Label(
            bottom, textvariable=self.status_var, anchor="w", bg="#e9e9e9",
            font=("Microsoft YaHei", 10), justify="left",
        ).pack(fill="x", padx=8, pady=2)
        tk.Label(
            bottom,
            text="左：原始图像    右：检测结果（红色方框=算法检测，绿色圆环=人工标注真值）",
            bg="#e9e9e9", fg="#555",
        ).pack(fill="x", padx=8)

        mid = tk.Frame(self.root, bg="#f4f4f4")
        mid.pack(fill="both", expand=True, padx=8)
        self.left_canvas = tk.Canvas(
            mid, bg="#222", width=660, height=600, highlightthickness=1, highlightbackground="#999"
        )
        self.left_canvas.pack(side="left", fill="both", expand=True, padx=(0, 4))
        self.right_canvas = tk.Canvas(
            mid, bg="#222", width=660, height=600, highlightthickness=1, highlightbackground="#999"
        )
        self.right_canvas.pack(side="left", fill="both", expand=True, padx=(4, 0))

    # ---------- 数据加载 ----------
    def _load_default(self):
        default_dir = ROOT / "data" / "IRDST_real" / "images" / "test"
        if default_dir.exists():
            self.frames = sorted([p for p in default_dir.iterdir() if p.suffix.lower() in IMG_EXTS])
            self.mask_dir = ROOT / "data" / "IRDST_real" / "masks" / "test"
            self.frame_idx = 0
            self.status_var.set(
                f"已加载 IRDST 测试序列（{len(self.frames)} 帧），点击“检测”或“播放”查看"
            )
            self.detect_current()
        else:
            self.status_var.set("未找到默认数据集，请点击“打开图片”或“打开文件夹”")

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

    # ---------- RDIAN ----------
    def _ensure_model(self) -> bool:
        if self.rdian is not None:
            return True
        if not self.ckpt_path.exists():
            messagebox.showerror(
                "缺少权重",
                f"找不到 RDIAN 权重：\n{self.ckpt_path}\n\n"
                f"请先用 train.py 训练，或点击“重新加载权重”选择其他 .pth.tar",
            )
            return False
        self.status_var.set("正在加载 RDIAN 模型…")
        self.root.update_idletasks()
        net = Net(model_name="RDIAN", mode="test")
        ckpt = torch.load(str(self.ckpt_path), map_location="cpu")
        net.load_state_dict(ckpt["state_dict"])
        net.eval().to(self.device)
        self.rdian = net
        self.epoch = ckpt.get("epoch", "?")
        n_params = sum(p.numel() for p in net.parameters())
        return True

    def _detect_rdian(self, gray: np.ndarray) -> np.ndarray:
        if not self._ensure_model():
            return np.zeros_like(gray, dtype=np.uint8)
        h, w = gray.shape
        x = (gray.astype(np.float32) - IRDST_MEAN) / IRDST_STD
        ph = (h + 31) // 32 * 32
        pw = (w + 31) // 32 * 32
        if (ph, pw) != (h, w):
            x = np.pad(x, ((0, ph - h), (0, pw - w)), mode="constant")
        t = torch.from_numpy(np.ascontiguousarray(x))[None, None].to(self.device)
        with torch.no_grad(), torch.amp.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.use_amp
        ):
            pred = self.rdian(t)
        if isinstance(pred, (list, tuple)):
            pred = pred[0]
        prob = pred[0, 0, :h, :w].float().cpu().numpy()
        return (prob > self.threshold_var.get()).astype(np.uint8) * 255

    def reload_model(self):
        path = filedialog.askopenfilename(
            title="选择 RDIAN 权重 (.pth.tar)",
            initialdir=str(DEFAULT_CKPT.parent),
            filetypes=[("PyTorch checkpoint", "*.pth.tar *.pth"), ("所有文件", "*.*")],
        )
        if not path:
            return
        self.ckpt_path = Path(path)
        self.rdian = None
        if self._ensure_model():
            n_params = sum(p.numel() for p in self.rdian.parameters())
            self.status_var.set(
                f"已加载 {self.ckpt_path.name}（epoch {self.epoch}，{n_params / 1e6:.3f}M 参数，{self.device.type}）"
            )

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

        t0 = time.perf_counter()
        if method == "RDIAN（深度）":
            det = self._detect_rdian(img)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            extra_info = f"epoch {getattr(self, 'epoch', '?')} 阈值 {self.threshold_var.get():.2f}"
        else:
            det = TRADITIONAL[method](img)
            extra_info = method
        dt = (time.perf_counter() - t0) * 1000

        n, _, _, _ = cv2.connectedComponentsWithStats((det > 0).astype(np.uint8), 8)
        n_targets = max(0, n - 1)

        vis = annotate_frame(img, det_mask=det, gt_mask=gt, index=self.frame_idx + 1)
        self._show(self.left_canvas, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), "left")
        self._show(self.right_canvas, vis, "right")

        metrics = ""
        if gt is not None:
            tg = target_level_match(det, gt)
            px = detection_metrics(det, gt)
            metrics = (
                f"  |  目标级Pd={tg['Pd']:.3f}  Fa={px['Fa_1e-3']:.3f}×10⁻³  F1={tg['F1']:.3f}"
            )
        self.status_var.set(
            f"帧 {self.frame_idx + 1}/{len(self.frames)}  {p.name}  |  {extra_info}  "
            f"检测 {n_targets} 个  用时 {dt:.1f} ms{metrics}"
        )

    def _show(self, canvas: tk.Canvas, bgr: np.ndarray, side: str):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        if cw <= 10 or ch <= 10:
            cw, ch = 660, 600
        scale = min(cw / w, ch / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        photo = ImageTk.PhotoImage(Image.fromarray(rgb).resize((nw, nh), Image.LANCZOS))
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
        self.root.after(80, self._play_loop)

    def next_frame(self):
        if self.frames:
            self.frame_idx = (self.frame_idx + 1) % len(self.frames)
            self.detect_current()

    def prev_frame(self):
        if self.frames:
            self.frame_idx = (self.frame_idx - 1) % len(self.frames)
            self.detect_current()

    # ---------- 视频 ----------
    def open_deep_video(self):
        video = ROOT / "results" / "basicirstd_rdian" / "detection_3000.mp4"
        if video.exists():
            os.startfile(str(video))
        else:
            messagebox.showinfo(
                "提示", "RDIAN 视频不存在，请先运行：\n"
                "python scripts\\make_basicirstd_video.py --pred-dir "
                "\"" + str(BASICIRSTD / "results" / "IRDST-real" / "RDIAN") + "\"",
            )

    def open_trad_video(self):
        video = ROOT / "results" / "improved_full" / "detection_3000.mp4"
        if video.exists():
            os.startfile(str(video))
        else:
            messagebox.showinfo("提示", "传统方法视频不存在，请先运行 make_3000_video.py")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="红外弱小目标检测演示 GUI（含深度 RDIAN）")
    parser.add_argument("--ckpt", default=str(DEFAULT_CKPT), help="RDIAN 权重路径 (.pth.tar)")
    parser.add_argument("--method", default="RDIAN（深度）", choices=METHODS)
    args = parser.parse_args()

    root = tk.Tk()
    app = App(root, ckpt_path=Path(args.ckpt))
    app.method_var.set(args.method)
    if os.environ.get("IR_GUI_TOPMOST") == "1":
        root.attributes("-topmost", True)

    if os.environ.get("IR_GUI_SELFTEST") == "1":
        def _selftest():
            app.detect_current()
            print("SELFTEST STATUS:", app.status_var.get())
            root.destroy()

        root.after(1200, _selftest)

    root.mainloop()


if __name__ == "__main__":
    main()
