"""课程知识点演示：把本设计用到的《智能图像处理》知识点逐个可视化。

对应课件章节（参考课程文件）：
1. 灰度空间 / 图像增强    —— 灰度直方图、直方图均衡
2. 频域空间              —— 傅里叶频谱、频域高通滤波
3. 形态学滤波            —— Top-hat（开运算估计背景）
4. 边缘检测              —— Sobel / Laplacian
5. 图像分割              —— Otsu 阈值、自适应阈值、连通域
6. 图像特征描述          —— 候选目标的面积/峰值/对比度特征

用法：
    python scripts/course_points_demo.py
输出：
    results/course_points/01_gray.png ... 06_features.png + summary.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from improved import detect_improved  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

DATA = ROOT.parent / "data" / "IRDST_real"
OUT = ROOT / "results" / "course_points"


def load_frame(name: str = "00000000.png") -> tuple[np.ndarray, np.ndarray]:
    img = cv2.imread(str(DATA / "images" / "test" / name), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(DATA / "masks" / "test" / name), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"找不到图像: {name}")
    gt = (mask > 0).astype(np.uint8) * 255 if mask is not None else None
    return img, gt


def save(fig, name: str) -> None:
    fig.tight_layout()
    path = OUT / name
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print("  ->", path.name)


def add_center_box(ax, mask, color="lime", label="真实目标"):
    if mask is None:
        return
    n, labels, stats, cent = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= 1:
            ax.add_patch(plt.Rectangle((x - 2, y - 2), w + 4, h + 4, fill=False, edgecolor=color, lw=1.2))
            ax.text(x, max(0, y - 6), label, color=color, fontsize=7)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    img, gt = load_frame()
    print("课程知识点演示，图像:", img.shape)

    # ---------- 1. 灰度空间 / 图像增强 ----------
    eq = cv2.equalizeHist(img)
    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    axs[0, 0].imshow(img, cmap="gray")
    axs[0, 0].set_title("原始红外图像（灰度空间）")
    axs[0, 0].axis("off")
    axs[0, 1].hist(img.ravel(), bins=64, color="steelblue")
    axs[0, 1].set_title("灰度直方图")
    axs[0, 1].set_xlabel("灰度值")
    axs[1, 0].imshow(eq, cmap="gray")
    axs[1, 0].set_title("直方图均衡（图像增强）")
    axs[1, 0].axis("off")
    axs[1, 1].imshow(cv2.absdiff(img, eq), cmap="inferno")
    axs[1, 1].set_title("增强前后差异（暗区被拉伸）")
    axs[1, 1].axis("off")
    fig.suptitle("知识点①：灰度空间与图像增强")
    save(fig, "01_gray.png")

    # ---------- 2. 频域空间 ----------
    f = np.fft.fftshift(np.fft.fft2(img.astype(np.float32)))
    mag = 20 * np.log(np.abs(f) + 1)
    rows, cols = img.shape
    cy, cx = rows // 2, cols // 2
    lp = np.zeros((rows, cols), np.uint8)
    cv2.circle(lp, (cx, cy), 20, 1, -1)
    low = np.fft.ifft2(np.fft.ifftshift(f * lp)).real
    high = np.maximum(img.astype(np.float32) - low, 0)
    high_norm = cv2.normalize(high, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    axs[0, 0].imshow(img, cmap="gray")
    axs[0, 0].set_title("原图")
    axs[0, 0].axis("off")
    axs[0, 1].imshow(mag, cmap="gray")
    axs[0, 1].set_title("傅里叶幅度谱（低频在中心）")
    axs[0, 1].axis("off")
    axs[1, 0].imshow(high_norm, cmap="inferno")
    axs[1, 0].set_title("频域高通滤波（保留小目标高频）")
    axs[1, 0].axis("off")
    axs[1, 1].imshow(img, cmap="gray")
    axs[1, 1].imshow(high_norm, cmap="jet", alpha=0.35)
    add_center_box(axs[1, 1], gt)
    axs[1, 1].set_title("高通响应叠加（可见目标位置）")
    axs[1, 1].axis("off")
    fig.suptitle("知识点②：频域空间（傅里叶变换 + 高通滤波）")
    save(fig, "02_frequency.png")

    # ---------- 3. 形态学滤波 ----------
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    opening = cv2.morphologyEx(img, cv2.MORPH_OPEN, se)
    tophat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, se)
    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    axs[0, 0].imshow(img, cmap="gray")
    axs[0, 0].set_title("原始图像")
    axs[0, 1].imshow(opening, cmap="gray")
    axs[0, 1].set_title("开运算（估计背景）")
    axs[1, 0].imshow(tophat, cmap="inferno")
    axs[1, 0].set_title("Top-hat = 原图 − 开运算")
    axs[1, 1].imshow(img, cmap="gray")
    axs[1, 1].imshow(tophat, cmap="jet", alpha=0.4)
    add_center_box(axs[1, 1], gt)
    axs[1, 1].set_title("Top-hat 响应叠加")
    for a in axs.flat:
        a.axis("off")
    fig.suptitle("知识点③：形态学滤波（开运算 / 顶帽变换）")
    save(fig, "03_morphology.png")

    # ---------- 4. 边缘检测 ----------
    sx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    sobel = cv2.normalize(cv2.magnitude(sx, sy), None, 0, 255, cv2.NORM_MINMAX)
    laplacian = cv2.normalize(cv2.Laplacian(img, cv2.CV_32F), None, 0, 255, cv2.NORM_MINMAX)
    ys, xs = np.where(gt > 0)
    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    axs[0, 0].imshow(img, cmap="gray")
    add_center_box(axs[0, 0], gt)
    axs[0, 0].set_title("原图 + 真实目标")
    axs[0, 1].imshow(sobel, cmap="gray")
    axs[0, 1].set_title("Sobel 梯度（边缘检测）")
    axs[1, 0].imshow(laplacian, cmap="gray")
    axs[1, 0].set_title("Laplacian 二阶微分")
    if len(xs):
        x0, y0 = max(0, int(xs.min()) - 20), max(0, int(ys.min()) - 20)
        crop = cv2.resize(sobel[y0:y0 + 40, x0:x0 + 40], (240, 240), interpolation=cv2.INTER_NEAREST)
        axs[1, 1].imshow(crop, cmap="gray")
    axs[1, 1].set_title("Sobel 局部放大（目标处无明显边缘）")
    for a in axs.flat:
        a.axis("off")
    fig.suptitle("知识点④：边缘检测（Sobel / Laplacian）")
    save(fig, "04_edge.png")

    # ---------- 5. 图像分割 ----------
    resp = tophat.astype(np.float32)
    resp_u8 = cv2.normalize(resp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    otsu_th, otsu_mask = cv2.threshold(resp_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(
        img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -8
    )
    ys, xs = np.where(gt > 0)
    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    axs[0, 0].imshow(otsu_mask, cmap="gray")
    axs[0, 0].set_title(f"Otsu 阈值分割（阈值={otsu_th:.0f}）")
    axs[0, 1].imshow(adaptive, cmap="gray")
    axs[0, 1].set_title("自适应阈值分割")
    axs[1, 0].imshow(img, cmap="gray")
    axs[1, 0].imshow(otsu_mask, cmap="autumn", alpha=0.35)
    add_center_box(axs[1, 0], gt)
    axs[1, 0].set_title("分割结果叠加")
    if len(xs):
        x0, y0 = max(0, int(xs.min()) - 20), max(0, int(ys.min()) - 20)
        crop = cv2.resize(img[y0:y0 + 40, x0:x0 + 40], (240, 240), interpolation=cv2.INTER_NEAREST)
        axs[1, 1].imshow(crop, cmap="gray")
    axs[1, 1].set_title("目标局部放大")
    for a in axs.flat:
        a.axis("off")
    fig.suptitle("知识点⑤：图像分割（阈值分割 / 连通域）")
    save(fig, "05_segmentation.png")

    # ---------- 6. 图像特征描述 ----------
    resp = tophat.astype(np.float32)
    mask = (resp > resp.mean() + 3.0 * resp.std()).astype(np.uint8)
    n, labels, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    bg_mean = float(img.mean())
    feats = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 1:
            continue
        ys_, xs_ = np.where(labels == i)
        peak = float(resp[ys_, xs_].max())
        contrast = float(img[ys_, xs_].mean() - bg_mean)
        feats.append((area, peak, contrast, stat_center(stats, i)))
    feats.sort(key=lambda t: t[1], reverse=True)
    print("  特征描述：候选目标数 =", len(feats))

    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    axs[0, 0].imshow(img, cmap="gray")
    for k, (area, peak, contrast, (cx, cy)) in enumerate(feats[:10]):
        axs[0, 0].plot([cx], [cy], "r+", ms=8)
        axs[0, 0].text(cx + 3, cy - 3, f"{k + 1}", color="red", fontsize=8)
    add_center_box(axs[0, 0], gt)
    axs[0, 0].set_title("候选目标（按峰值响应排序）")
    axs[0, 0].axis("off")

    labels_txt = [f"#{k + 1}" for k in range(min(10, len(feats)))]
    peaks = [f[1] for f in feats[:10]]
    x = np.arange(len(labels_txt))
    axs[0, 1].bar(x, peaks, color="#2E75B6")
    axs[0, 1].set_xticks(x)
    axs[0, 1].set_xticklabels(labels_txt)
    axs[0, 1].set_ylabel("峰值响应")
    axs[0, 1].set_title("候选目标峰值响应")

    areas = [f[0] for f in feats[:10]]
    axs[1, 0].bar(x, areas, color="#ED7D31")
    axs[1, 0].set_xticks(x)
    axs[1, 0].set_xticklabels(labels_txt)
    axs[1, 0].set_ylabel("面积（像素）")
    axs[1, 0].set_title("候选目标面积")

    top1 = feats[0] if feats else None
    if top1:
        cx, cy = top1[3]
        x0, y0 = max(0, int(cx) - 20), max(0, int(cy) - 20)
        crop = cv2.resize(img[y0:y0 + 40, x0:x0 + 40], (240, 240), interpolation=cv2.INTER_NEAREST)
        axs[1, 1].imshow(crop, cmap="gray")
    axs[1, 1].set_title("最高峰值候选局部放大")
    axs[1, 1].axis("off")
    fig.suptitle("知识点⑥：图像特征描述（面积、峰值、对比度）")
    save(fig, "06_features.png")

    # ---------- 汇总拼图 ----------
    imgs = [cv2.imread(str(OUT / f"{i:02d}_{n}.png")) for i, n in [
        (1, "gray"), (2, "frequency"), (3, "morphology"),
        (4, "edge"), (5, "segmentation"), (6, "features"),
    ]]
    imgs = [im for im in imgs if im is not None]
    if imgs:
        h = max(im.shape[0] for im in imgs)
        w = max(im.shape[1] for im in imgs)
        canvas = np.full((h * 2, w * 3, 3), 255, np.uint8)
        for idx, im in enumerate(imgs):
            r, c = divmod(idx, 3)
            canvas[r * h:r * h + im.shape[0], c * w:c * w + im.shape[1]] = im
        cv2.imwrite(str(OUT / "summary.png"), canvas)
        print("  -> summary.png")

    print(f"\n全部知识点演示图已输出到: {OUT}")
    print("对应课件：灰度空间/图像增强、频域空间、形态学滤波、边缘检测、图像分割、特征描述（≥3 个知识点）")


def stat_center(stats, i):
    x, y, w, h = stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
    return x + w // 2, y + h // 2


if __name__ == "__main__":
    main()
