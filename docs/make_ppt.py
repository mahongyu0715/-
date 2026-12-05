# -*- coding: utf-8 -*-
"""生成图文并茂的课程设计答辩 PPT（24 页，红外弱小目标检测 第 2 题）。

配图来自 shared/results/report_figures_deep/（由 classic/scripts/make_ppt_assets.py 与
shared/scripts/make_deep_figures.py 生成），指标为实测结果。

用法：
    python docs/make_ppt_v2.py
"""
from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / 'shared' / 'results' / 'report_figures_deep'
OUT = ROOT / 'docs' / '课程设计答辩_红外弱小目标检测.pptx'

DARK = RGBColor(0x1F, 0x4E, 0x79)
ACCENT = RGBColor(0x2E, 0x75, 0xB6)
GRAY = RGBColor(0x59, 0x59, 0x59)
LIGHT = RGBColor(0xEE, 0xF3, 0xF9)
PALE = RGBColor(0xFF, 0xF4, 0xD6)
RED = RGBColor(0xC0, 0x39, 0x2B)
GREEN = RGBColor(0x1E, 0x7B, 0x34)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEXT = RGBColor(0x22, 0x22, 0x22)

FONT = '微软雅黑'
W, H = Inches(13.333), Inches(7.5)


# ---------------- 基础组件 ----------------
def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def head(slide, title, subtitle=None):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, Inches(0.12))
    bar.fill.solid(); bar.fill.fore_color.rgb = DARK; bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.28), W - Inches(1.1), Inches(0.72))
    r = tb.text_frame.paragraphs[0].add_run()
    r.text = title
    r.font.size = Pt(27); r.font.bold = True; r.font.name = FONT; r.font.color.rgb = DARK

    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.57), Inches(1.03),
                                  Inches(1.9), Inches(0.045))
    line.fill.solid(); line.fill.fore_color.rgb = ACCENT; line.line.fill.background()

    if subtitle:
        st = slide.shapes.add_textbox(Inches(0.55), Inches(1.1), W - Inches(1.1), Inches(0.36))
        sr = st.text_frame.paragraphs[0].add_run()
        sr.text = subtitle
        sr.font.size = Pt(13.5); sr.font.name = FONT; sr.font.color.rgb = GRAY


def bullets(slide, items, left=Inches(0.7), top=Inches(1.55), width=None,
            height=Inches(5.3), size=17, spacing=7):
    if width is None:
        width = W - Inches(1.4)
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    first = True
    for item in items:
        text, level = item if isinstance(item, tuple) else (item, 0)
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(spacing)
        pPr = p._p.get_or_add_pPr()
        pPr.set('marL', str(int(Inches(0.26 if level == 0 else 0.52))))
        pPr.set('indent', str(-int(Inches(0.26))))
        r = p.add_run()
        r.text = ('• ' if level == 0 else '– ') + text
        r.font.size = Pt(size if level == 0 else size - 2.5)
        r.font.name = FONT
        r.font.color.rgb = TEXT if level == 0 else GRAY
        r.font.bold = (level == 0 and text.endswith('：'))
    return box


def kpi(slide, items, top, height=Inches(0.95), left=Inches(0.7), width=None, gap=Inches(0.18)):
    """关键数字卡片：items = [(数值, 说明, 颜色)]"""
    if width is None:
        width = W - Inches(1.4)
    n = len(items)
    card_w = int((width - gap * (n - 1)) / n)
    for i, (value, label, color) in enumerate(items):
        x = left + i * (card_w + gap)
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, top, card_w, height)
        box.fill.solid(); box.fill.fore_color.rgb = LIGHT
        box.line.color.rgb = color; box.line.width = Pt(1.2)
        box.adjustments[0] = 0.12
        tf = box.text_frame
        tf.word_wrap = True
        tf.margin_top = Pt(2); tf.margin_bottom = Pt(2)
        p1 = tf.paragraphs[0]
        p1.alignment = PP_ALIGN.CENTER
        r1 = p1.add_run(); r1.text = value
        r1.font.size = Pt(22); r1.font.bold = True; r1.font.name = FONT; r1.font.color.rgb = color
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        r2 = p2.add_run(); r2.text = label
        r2.font.size = Pt(11); r2.font.name = FONT; r2.font.color.rgb = GRAY


def picture(slide, name, left, top, max_w, max_h):
    path = FIG / name
    if not path.exists():
        return False
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w, h = int(iw * scale), int(ih * scale)
    slide.shapes.add_picture(str(path), Emu(int(left + (max_w - w) / 2)),
                             Emu(int(top + (max_h - h) / 2)), Emu(w), Emu(h))
    return True


def caption(slide, text, top, left=Inches(0.8), width=None, size=12):
    if width is None:
        width = W - Inches(1.6)
    tb = slide.shapes.add_textbox(left, top, width, Inches(0.32))
    p = tb.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = text
    r.font.size = Pt(size); r.font.name = FONT; r.font.color.rgb = GRAY


def table(slide, data, left, top, width, height, col_widths=None,
          font_size=12, highlight=(), header_rows=1):
    rows, cols = len(data), len(data[0])
    tbl = slide.shapes.add_table(rows, cols, left, top, width, height).table
    if col_widths:
        total = sum(col_widths)
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Emu(int(width * cw / total))
    for r, row in enumerate(data):
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.text = str(val)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.05); cell.margin_right = Inches(0.05)
            cell.margin_top = Inches(0.01); cell.margin_bottom = Inches(0.01)
            is_head = r < header_rows
            cell.fill.solid()
            cell.fill.fore_color.rgb = DARK if is_head else (PALE if r in highlight else WHITE)
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER
                for run in p.runs:
                    run.font.size = Pt(font_size)
                    run.font.name = FONT
                    run.font.bold = is_head or r in highlight
                    run.font.color.rgb = WHITE if is_head else TEXT
    return tbl


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def section_chip(slide, text, x, y, color=ACCENT, width=Inches(2.4), size=12):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, width, Inches(0.36))
    box.fill.solid(); box.fill.fore_color.rgb = color; box.line.fill.background()
    box.adjustments[0] = 0.3
    p = box.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = text
    r.font.size = Pt(size); r.font.bold = True; r.font.name = FONT; r.font.color.rgb = WHITE


def load_metrics():
    def one(p):
        return pd.read_csv(p).iloc[0] if p.exists() else None
    return {
        'trad': one(ROOT / 'classic' / 'results' / 'improved_full' / 'summary.csv'),
        'ep15': one(ROOT / 'shared' / 'results' / 'basicirstd_rdian_epoch15' / 'summary.csv'),
        'ep40': one(ROOT / 'shared' / 'results' / 'basicirstd_rdian' / 'summary.csv'),
    }


def extract_frame(video: Path, out: Path, frame_no=120):
    """从检测视频里抽一帧作为演示截图（保证 PPT 与交付视频口径一致）。"""
    if not video.exists():
        return None
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    cv2.imwrite(str(out), frame)
    return out


def refresh_demo_frames():
    """重建 PPT 前刷新两段视频的演示帧。"""
    extract_frame(ROOT / 'classic' / 'results' / 'improved_full' / 'detection_3000.mp4',
                  FIG / 'demo_frame_trad.png', frame_no=120)
    extract_frame(ROOT / 'shared' / 'results' / 'basicirstd_rdian' / 'detection_3000.mp4',
                  FIG / 'demo_frame_rdian.png', frame_no=120)


# ---------------- 幻灯片 ----------------
def slide_cover(prs):
    s = blank(prs)
    band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, Inches(2.5))
    band.fill.solid(); band.fill.fore_color.rgb = DARK; band.line.fill.background()

    tb = s.shapes.add_textbox(Inches(0.85), Inches(0.7), W - Inches(1.7), Inches(1.0))
    r = tb.text_frame.paragraphs[0].add_run()
    r.text = '红外弱小目标检测'
    r.font.size = Pt(46); r.font.bold = True; r.font.name = FONT; r.font.color.rgb = WHITE

    tb2 = s.shapes.add_textbox(Inches(0.9), Inches(1.68), W - Inches(1.8), Inches(0.5))
    r2 = tb2.text_frame.paragraphs[0].add_run()
    r2.text = '多尺度对比度与形态学融合的改进算法  ·  附深度学习对比实验'
    r2.font.size = Pt(18); r2.font.name = FONT; r2.font.color.rgb = RGBColor(0xCF, 0xE2, 0xF3)

    info = [('课程', '智能图像处理 课程设计  ·  第 2 题：弱小目标检测（<9×9）'),
            ('数据集', 'IRDST 真实子集  训练 32,523 帧 / 测试 8,130 帧'),
            ('组号 / 成员', '第 6 组   马宏宇、刘卓杰、王忠晖、杨婷、王思茜、唐锐'),
            ('汇报日期', '2026 年 12 月 24 日')]
    y = 3.0
    for k, v in info:
        chip = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.9), Inches(y),
                                  Inches(1.55), Inches(0.42))
        chip.fill.solid(); chip.fill.fore_color.rgb = ACCENT; chip.line.fill.background()
        chip.adjustments[0] = 0.25
        p = chip.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        rr = p.add_run(); rr.text = k
        rr.font.size = Pt(12); rr.font.bold = True; rr.font.name = FONT; rr.font.color.rgb = WHITE

        tv = s.shapes.add_textbox(Inches(2.6), Inches(y + 0.03), W - Inches(3.4), Inches(0.42))
        rv = tv.text_frame.paragraphs[0].add_run(); rv.text = v
        rv.font.size = Pt(15); rv.font.name = FONT; rv.font.color.rgb = TEXT
        y += 0.72

    kpi(s, [('0.958', '目标级检出率 Pd', GREEN), ('0.145×10⁻³', '虚警率 Fa', ACCENT),
            ('13.3×', '虚警较 MPCM 下降', RED), ('3000', '帧检测视频', DARK)],
        Inches(5.95), height=Inches(0.9))
    notes(s, '开场 15 秒自我介绍与题目说明。')


def slide_toc(prs):
    s = blank(prs)
    head(s, '汇报目录')
    items = [('01', '研究背景与任务要求'), ('02', '数据集与评价指标'),
             ('03', '相关工作调研'), ('04', '基线方法：Top-hat / MPCM'),
             ('05', '改进算法 V2（6 项改进）'), ('06', '实验设置与定量结果'),
             ('07', '消融实验与可视化'), ('08', '深度学习对比实验'),
             ('09', '结论与展望'), ('10', '分工与致谢')]
    for i, (num, text) in enumerate(items):
        col, row = i // 5, i % 5
        x = Inches(0.9 + col * 6.1)
        y = Inches(1.65 + row * 1.02)
        num_box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, Inches(0.78), Inches(0.62))
        num_box.fill.solid(); num_box.fill.fore_color.rgb = DARK if col == 0 else ACCENT
        num_box.line.fill.background(); num_box.adjustments[0] = 0.2
        p = num_box.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = num
        r.font.size = Pt(20); r.font.bold = True; r.font.name = FONT; r.font.color.rgb = WHITE

        tv = s.shapes.add_textbox(x + Inches(0.95), y + Inches(0.08), Inches(5.0), Inches(0.5))
        rv = tv.text_frame.paragraphs[0].add_run(); rv.text = text
        rv.font.size = Pt(17); rv.font.name = FONT; rv.font.color.rgb = TEXT
    notes(s, '汇报节奏：背景 1 分钟、方法 3 分钟、结果 2 分钟、深度对比 1.5 分钟、结论 30 秒。')


def slide_background(prs):
    s = blank(prs)
    head(s, '研究背景与检测难点', '红外成像不受光照影响，广泛用于夜间与远距离探测')
    bullets(s, [
        '典型应用：',
        ('安防监控、预警探测、遥感对地观测、精确制导', 1),
        '弱小目标的定义：',
        ('尺寸小于 9×9 像素，实测平均面积仅 9.9 像素，无纹理与形状信息', 1),
        '四大难点：',
        ('目标小 → 可用特征极少，易被噪声淹没', 1),
        ('信噪比低 → 目标与背景灰度接近，阈值难确定', 1),
        ('背景复杂 → 云边缘、建筑角点产生大量虚警', 1),
        ('工程约束 → 要求低虚警、可解释、可在 CPU 上实时运行', 1),
    ], left=Inches(0.65), width=Inches(6.0), top=Inches(1.55), height=Inches(5.4), size=15, spacing=6)
    picture(s, 'fig_scenes.png', Inches(6.75), Inches(1.55), Inches(6.1), Inches(4.9))
    caption(s, 'IRDST 真实场景示例：绿圈为人工标注真值（放大显示）', Inches(5.65),
            left=Inches(6.75), width=Inches(6.1), size=11)
    notes(s, '用右侧真实场景说明：目标只有几个像素，人眼都要仔细看。')


def slide_requirement(prs, trad):
    s = blank(prs)
    head(s, '任务要求与本组完成情况', '题目 2：针对弱小目标（<9×9）检测设计算法模型，提出改进策略')
    table(s, [
        ['题目要求', '本组完成情况', '对应材料'],
        ['设计弱小目标检测算法模型', '改进算法 V2：多尺度 MPCM + Top-hat 融合 + CFAR 归一化 + 自适应筛选', 'classic/src/improved.py'],
        ['提出改进策略', '6 项改进，每项均有动机说明与消融实验支撑', 'docs/改进说明.md'],
        ['在 IRDST 数据集上测试', 'IRDST 真实子集全量：训练 32,523 帧 / 测试 8,130 帧', 'data/IRDST_real'],
        ['给出定量评价结果', '像素级 Pd/Fa/F1 + 目标级 Pd/F1 + mIoU，含基线与消融', 'results/*/summary.csv'],
        ['≥3000 张检测结果（视频）', '检测视频 3000 帧 / 10 fps / 5 分钟（红框检测、绿圈真值）', 'detection_3000.mp4'],
        ['（加分）深度学习对比', 'RDIAN 在 4GB 显存下训练 40 轮，统一口径对比 + 工作点分析', 'shared/results/basicirstd_rdian'],
    ], Inches(0.65), Inches(1.6), W - Inches(1.3), Inches(3.7),
        col_widths=[3.0, 6.4, 3.0], font_size=12, highlight=(2, 5))
    kpi(s, [('6', '项改进（P1–P6）', ACCENT), ('8,130', '帧全量测试', GREEN),
            ('3,000', '帧视频结果', DARK), ('21', '页答辩材料', RED)],
        Inches(5.65), height=Inches(0.95))
    notes(s, '逐条对应题目要求，最后一行是额外加分项。')


def slide_dataset(prs):
    s = blank(prs)
    head(s, '数据集：IRDST 真实子集', '北航发布的大规模红外弱小目标数据集（TGRS 2023 / RDIAN 论文配套）')
    bullets(s, [
        '规模：真实场景 40,650 帧 / 85 个场景（另有 102,077 帧仿真数据未使用）',
        '划分：4:1，训练 32,523 帧用于参数验证，测试 8,130 帧仅用于最终评价，两者无重叠',
        '标注：像素级掩码 + 边界框 + 中心点三类标注',
        '场景：云层、山地、海面、建筑等复杂背景，含大量高对比度干扰',
    ], top=Inches(1.5), height=Inches(1.5), size=14.5, spacing=5)
    picture(s, 'fig_target_size.png', Inches(0.6), Inches(3.0), W - Inches(1.2), Inches(3.6))
    kpi(s, [('8,341', '测试集目标总数', ACCENT), ('97.1%', '目标 < 9×9 像素', RED),
            ('9.9 px', '目标平均面积', GREEN), ('1.03', '每帧平均目标数', DARK)],
        Inches(6.55), height=Inches(0.8))
    notes(s, '关键论点：数据集 97.1% 的目标小于 9×9，完全符合题目定义。')


def slide_metrics(prs):
    s = blank(prs)
    head(s, '评价指标：像素级 + 目标级双口径', '目标只有几个像素，单一指标无法反映真实检测能力')
    table(s, [
        ['层级', '指标', '定义', '说明'],
        ['像素级', 'Pd（检测率）', 'TP / (TP + FN)', '检出的目标像素占真值像素比例'],
        ['像素级', 'Fa（虚警率）', 'FP / 总像素数', '单位 ×10⁻³，越小越好'],
        ['像素级', 'F1', '2·P·R / (P + R)', '综合精确率与召回率'],
        ['像素级', 'mIoU', '交集 / 并集', '分割质量整体度量'],
        ['目标级', 'Pd（检出率）', '命中目标数 / 真值目标数', '预测中心与真值距离 ≤4 px 视为命中'],
        ['目标级', 'F1', '2·P·R / (P + R)', 'P = 命中数 / 预测数，对虚警敏感'],
    ], Inches(0.65), Inches(1.6), W - Inches(1.3), Inches(3.5),
        col_widths=[1.3, 2.4, 3.0, 4.6], font_size=12.5, highlight=(5, 6))
    bullets(s, [
        '像素级衡量“覆盖了多少目标像素”，目标级衡量“目标是否被报对”',
        '我们同时报告两者，并在深度对比中统一使用同一套评估脚本，保证可比性',
    ], top=Inches(5.4), height=Inches(1.6), size=14.5, spacing=6)
    notes(s, '老师可能问为什么两套指标：目标只有几像素，像素级会被大面积背景稀释。')


def slide_related(prs):
    s = blank(prs)
    head(s, '相关工作调研：传统方法与深度方法')

    section_chip(s, '传统方法（无需训练，依赖先验）', Inches(0.65), Inches(1.5), ACCENT, Inches(4.4))
    bullets(s, [
        '滤波类：Top-hat 形态学、中值/高通滤波、小波变换',
        '人类视觉系统类：LCM / MPCM 局部对比度、IPI 低秩稀疏分解',
        '优点：可解释、CPU 实时、无需训练数据',
        '缺点：参数敏感，复杂背景下虚警高、泛化差',
    ], left=Inches(0.65), width=Inches(6.0), top=Inches(2.05), height=Inches(2.4), size=14.5, spacing=6)

    section_chip(s, '深度学习方法（数据驱动）', Inches(6.85), Inches(1.5), RED, Inches(3.6))
    bullets(s, [
        'ACM（注意力跨尺度）、DNANet（密集嵌套）',
        'RDIAN（感受野 + 方向注意力，IRDST 配套方法）',
        'ISNet、UIUNet 等分割框架迁移',
        '优点：虚警低、精度高；缺点：依赖大规模标注、训练成本高',
    ], left=Inches(6.85), width=Inches(5.8), top=Inches(2.05), height=Inches(2.4), size=14.5, spacing=6)

    strip = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(4.85),
                               W - Inches(1.3), Inches(1.7))
    strip.fill.solid(); strip.fill.fore_color.rgb = LIGHT
    strip.line.color.rgb = ACCENT; strip.line.width = Pt(1.2)
    strip.adjustments[0] = 0.06
    tf = strip.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.3); tf.margin_top = Inches(0.15)
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = '本组路线选择'
    r.font.size = Pt(15); r.font.bold = True; r.font.name = FONT; r.font.color.rgb = DARK
    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = ('以传统方法为主线做工程化改进（零训练、CPU 实时、可解释），'
               '并用 IRDST 原论文的深度模型 RDIAN 做对照实验，客观量化两条路线的差异与代价。')
    r2.font.size = Pt(14); r2.font.name = FONT; r2.font.color.rgb = TEXT
    notes(s, '体现调研充分性：两条路线都覆盖，并说明为什么以传统方法为主线。')


def slide_tophat(prs):
    s = blank(prs)
    head(s, '基线方法一：Top-hat 形态学变换', '用开运算估计背景，原图减背景突出小目标')
    picture(s, 'fig_tophat_demo.png', Inches(0.5), Inches(1.5), Inches(8.4), Inches(5.2))
    bullets(s, [
        '原理：',
        ('白顶帽 = 原图 − 开运算(原图)', 1),
        ('小目标尺寸小于结构元，被保留下来', 1),
        '参数：结构元 9×9 椭圆核 + 自适应阈值',
        '优点：计算极快、物理意义清晰',
        '局限（见图 d）：',
        ('亮度较高的地面/建筑被整体保留', 1),
        ('强边缘区域虚警成片出现', 1),
    ], left=Inches(9.1), width=Inches(3.8), top=Inches(1.55), height=Inches(5.2),
        size=13.5, spacing=5)
    notes(s, '重点指出 (d) 中地面亮区出现成片虚警——这正是我们要改进的地方。')


def slide_mpcm(prs):
    s = blank(prs)
    head(s, '基线方法二：MPCM 多尺度局部对比度', '中心 patch 比周围 8 个邻居都亮 → 判为目标')
    picture(s, 'fig_mpcm_demo.png', Inches(0.4), Inches(1.45), W - Inches(0.8), Inches(4.3))
    bullets(s, [
        '核心公式：C = max_s min_i [ m₀ˢ − mᵢˢ ]，m₀ 为中心 patch 均值，mᵢ 为 8 邻居均值',
        '多尺度（1/2/3/5）取最大，兼顾 1~2 像素极弱小目标与稍大目标',
        '优点：对弱小目标比 Top-hat 更敏感，目标级 Pd 可达 0.926',
        '局限：云边缘、纹理区同样满足“比周围亮”，虚警反而更高（Fa 1.97×10⁻³）',
    ], top=Inches(5.9), height=Inches(1.4), size=14, spacing=4)
    notes(s, 'MPCM 是改进的基础，后续 6 项改进都针对它的局限。')


def slide_pipeline(prs):
    s = blank(prs)
    head(s, '改进算法 V2 总览', '在 MPCM 基础上做 6 项改进，按“增强 → 归一化 → 筛选”三段式设计')
    picture(s, 'fig_pipeline.png', Inches(0.3), Inches(1.4), W - Inches(0.6), Inches(3.4))

    items = [('P1', '多尺度加入 scale=1', '覆盖 1~2 像素目标'),
             ('P2', 'Top-hat 双路融合', '压制云边缘虚警'),
             ('P3', '局部归一化 31×31', '削弱大尺度杂波'),
             ('P4', '自适应阈值 μ+3σ', '适应不同场景'),
             ('P5', '自适应候选筛选', '数量随目标自适应'),
             ('P6', '开运算 + 面积筛选', '去噪点与云块')]
    x0, y0 = Inches(0.5), Inches(5.0)
    w_box, gap = Inches(2.0), Inches(0.12)
    for i, (code, name, desc) in enumerate(items):
        x = x0 + i * (w_box + gap)
        box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y0, w_box, Inches(1.35))
        box.fill.solid(); box.fill.fore_color.rgb = LIGHT
        box.line.color.rgb = ACCENT; box.line.width = Pt(1.1)
        box.adjustments[0] = 0.08
        tf = box.text_frame; tf.word_wrap = True
        tf.margin_top = Pt(4); tf.margin_left = Pt(4); tf.margin_right = Pt(4)
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = code
        r.font.size = Pt(17); r.font.bold = True; r.font.name = FONT; r.font.color.rgb = RED
        p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
        r2 = p2.add_run(); r2.text = name
        r2.font.size = Pt(11); r2.font.bold = True; r2.font.name = FONT; r2.font.color.rgb = TEXT
        p3 = tf.add_paragraph(); p3.alignment = PP_ALIGN.CENTER
        r3 = p3.add_run(); r3.text = desc
        r3.font.size = Pt(9.5); r3.font.name = FONT; r3.font.color.rgb = GRAY
    notes(s, '强调设计逻辑：先增强响应，再归一化定阈值，最后筛选控制数量。')


def slide_improve_a(prs):
    s = blank(prs)
    head(s, '改进细节 A：响应增强（P1 + P2）', '解决“漏检弱目标”与“云边缘虚警”两个矛盾')
    bullets(s, [
        'P1 多尺度 MPCM 加入 scale=1：',
        ('红外弱小目标常见 1~2 像素，原尺度（2/3/5）会漏掉最弱的点', 1),
        ('加入最小尺度后，600 帧子集目标级 Pd 提升约 0.5 个百分点', 1),
        'P2 Top-hat 与 MPCM 双路融合：',
        ('resp = max(MPCM 响应, Top-hat 响应)，两者同为灰度差量纲，可直接比较', 1),
        ('MPCM 对弱目标敏感但易受云边缘干扰；Top-hat 对孤立目标干净', 1),
        ('融合后“只有一路强”的虚警被抑制，两路都强的真目标被保留', 1),
        '对照实验：先 z-score 标准化再融合反而更差（目标级 Pd 0.937 vs 0.953），故不标准化',
    ], left=Inches(0.65), width=Inches(7.4), top=Inches(1.55), height=Inches(5.3), size=15, spacing=7)
    kpi(s, [('8×', 'Fa 由 2.83 降至 0.351', GREEN),
            ('+0.5 pp', '目标级 Pd 提升（P1）', RED)],
        Inches(1.6), height=Inches(1.4), left=Inches(8.35), width=Inches(4.3), gap=Inches(0.2))
    box = s.shapes.add_textbox(Inches(8.35), Inches(3.35), Inches(4.3), Inches(2.9))
    tf = box.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = '为什么这样设计'
    r.font.size = Pt(14); r.font.bold = True; r.font.name = FONT; r.font.color.rgb = DARK
    for t in ['单靠 MPCM：弱目标好、虚警多',
              '单靠 Top-hat：干净但漏检多',
              '两路取 max：只保留“至少一路强”的候选，实现取长补短']:
        p2 = tf.add_paragraph(); p2.space_before = Pt(6)
        r2 = p2.add_run(); r2.text = '· ' + t
        r2.font.size = Pt(12.5); r2.font.name = FONT; r2.font.color.rgb = TEXT
    notes(s, '这一步是降虚警最关键的设计，用消融数据（B→C）直接支撑。')


def slide_improve_b(prs):
    s = blank(prs)
    head(s, '改进细节 B：归一化与筛选（P3–P6）', '“阈值放宽保召回，后处理收紧保精度”')
    table(s, [
        ['编号', '改进', '做法', '解决的问题'],
        ['P3', '局部归一化', 'C = (R − μ_local)/(σ_local + ε)，窗口 31×31', '云层等大尺度起伏使全局阈值失效'],
        ['P4', '自适应阈值', 'C > μ + k·σ，k = 3.0（每帧独立统计）', '固定阈值无法适应不同场景'],
        ['P5', '自适应筛选', '保留峰值 ≥ 0.6×最高峰值的候选，最多 50 个', '固定 top-K 在目标多时漏检'],
        ['P6', '形态学后处理', '3×3 开运算 + 连通域面积 1~200 px', '单像素噪声与云块虚警'],
    ], Inches(0.65), Inches(1.55), W - Inches(1.3), Inches(2.4),
        col_widths=[0.9, 2.2, 5.4, 4.4], font_size=12.5, highlight=(2, 3))
    kpi(s, [('0.145×10⁻³', '最终虚警率 Fa', GREEN), ('0.958', '目标级检出率 Pd', ACCENT),
            ('19×', '像素级 F1 较 MPCM 提升', RED)],
        Inches(4.25), height=Inches(1.0))
    bullets(s, [
        '设计思想：把“找目标”和“控制数量”解耦——阈值只负责不漏，筛选负责不误',
        'α=0.6 的依据：α=0.7 时 F1 更高但会漏低对比度弱目标；α=0.5 虚警明显增多',
        '这组参数在验证子集上网格搜索得到，全量测试集只用于最终评价，避免过拟合',
    ], top=Inches(5.5), height=Inches(1.6), size=14.5, spacing=6)
    notes(s, '强调“解耦”思想：阈值管召回，筛选管精度。')


def slide_setup(prs):
    s = blank(prs)
    head(s, '实验设置与可复现性')
    table(s, [
        ['项目', '配置'],
        ['数据', 'IRDST 真实子集：训练 32,523 帧 / 测试 8,130 帧（720×480，不缩放）'],
        ['改进 V2 参数', 'scales=(1,2,3,5)、win=31、k=3.0、α=0.6、topk=50、面积 ≤200 px'],
        ['运行环境', 'Python 3.13 + OpenCV（CPU，i5-11400H），单帧 60~100 ms'],
        ['深度对比', 'RDIAN（deep/ 分支，源自 BasicIRSTD），torch 2.7 + CUDA 12.6，RTX 3050 4GB'],
        ['深度训练策略', 'bf16 混合精度、batch 16、Adagrad lr=0.005、40 epochs、GPU 锁频 1200MHz'],
        ['可复现性', '固定随机种子；所有方法用同一评估脚本计算指标；脚本与中间结果全部保留'],
    ], Inches(0.65), Inches(1.55), W - Inches(1.3), Inches(3.4),
        col_widths=[2.4, 7.6], font_size=13, highlight=(6,))
    kpi(s, [('60~100 ms', '传统方法单帧 CPU 耗时', ACCENT), ('1.5 GB', '深度训练峰值显存', GREEN),
            ('6.6 h', 'RDIAN 训练总耗时', RED), ('0', '传统方法训练成本', DARK)],
        Inches(5.25), height=Inches(1.05))
    caption(s, '说明：所有实验在同一台笔记本（RTX 3050 4GB）上完成，未使用额外算力',
            Inches(6.6), size=12)
    notes(s, '突出工程可行性：4GB 笔记本显卡完成全部实验。')


def slide_results(prs):
    s = blank(prs)
    head(s, '定量结果：基线 vs 改进 V2', 'IRDST 测试集 8,130 帧（Top-hat / MPCM 为同一 600 帧子集）')
    table(s, [
        ['方法', '像素 Pd', 'Fa（×10⁻³）', '像素 F1', '目标级 Pd', '目标级 F1'],
        ['Top-hat', '0.369', '1.82', '0.017', '0.504', '0.015'],
        ['MPCM', '0.754', '1.92', '0.021', '0.940', '0.010'],
        ['改进 V2（本组）', '0.904', '0.145', '0.399', '0.958', '0.515'],
    ], Inches(0.65), Inches(1.5), W - Inches(1.3), Inches(1.7),
        col_widths=[2.6, 1.5, 1.7, 1.5, 1.7, 1.7], font_size=13, highlight=(3,))
    picture(s, 'fig_baseline_compare.png', Inches(1.3), Inches(3.35), Inches(10.7), Inches(3.1))
    bullets(s, [
        '相对 MPCM：目标级 Pd +1.8 个百分点，Fa 降低 13.3 倍',
        '相对 Top-hat：全部指标提升，Fa 降低 12.5 倍',
    ], top=Inches(6.6), height=Inches(0.7), size=13, spacing=2)
    notes(s, '核心结果页：先读表，再指出两张柱状图的量级差异。')


def slide_ablation(prs):
    s = blank(prs)
    head(s, '消融实验：每项改进的贡献', '600 帧子集，A→D 逐项叠加')
    picture(s, 'fig_ablation.png', Inches(0.5), Inches(1.45), Inches(8.6), Inches(4.4))
    table(s, [
        ['变体', 'Pd', 'Fa', 'F1'],
        ['A', '0.981', '3.14', '0.019'],
        ['B', '0.997', '2.83', '0.010'],
        ['C', '0.976', '0.351', '0.145'],
        ['D', '0.954', '0.143', '0.397'],
    ], Inches(9.35), Inches(1.55), Inches(3.4), Inches(2.1),
        col_widths=[0.9, 0.9, 1.0, 0.9], font_size=11.5, highlight=(4,))
    bullets(s, [
        'B→C：Top-hat 融合使 Fa 从 2.83 降到 0.351（约 8 倍）',
        'C→D：自适应筛选再降到 0.143，F1 从 0.145 提升到 0.397',
        '代价：Pd 从 0.981 略降到 0.954，换取虚警数量级下降',
    ], left=Inches(9.3), width=Inches(3.5), top=Inches(3.85), height=Inches(2.2),
        size=11.5, spacing=5)
    notes(s, '对应评分标准中的“充分性”，逐项叠加，逻辑闭环。')


def slide_scenes(prs):
    s = blank(prs)
    head(s, '典型场景可视化', '红框=算法检测，绿色圆环=人工标注真值（标记放大便于观看）')
    picture(s, 'fig_scenes.png', Inches(0.4), Inches(1.4), W - Inches(0.8), Inches(5.5))
    caption(s, '6 个典型场景均能正确定位目标；云层与亮背景场景仍存在少量虚警',
            Inches(6.98), size=12)
    notes(s, '逐图说明：云层、山地、建筑、低对比度、多干扰、亮背景。')


def slide_failures(prs):
    s = blank(prs)
    head(s, '失败案例分析', '漏检多发生在极低对比度目标；虚警集中在强边缘与亮背景')
    picture(s, 'fig_failures.png', Inches(0.45), Inches(1.45), Inches(8.7), Inches(5.3))
    bullets(s, [
        '漏检原因：',
        ('目标灰度与背景几乎一致，响应图上没有明显峰值', 1),
        ('小目标被云层纹理包围，被误判为背景', 1),
        '虚警原因：',
        ('云边缘、电线杆、建筑棱角具有单边高对比度', 1),
        ('局部归一化会放大这类边缘响应', 1),
        '改进方向：',
        ('利用帧间时序一致性剔除孤立虚警', 1),
        ('引入形状/对比度二次判别', 1),
    ], left=Inches(9.35), width=Inches(3.5), top=Inches(1.5), height=Inches(5.2),
        size=12, spacing=4)
    notes(s, '主动剖析失败案例，体现对问题的理解深度（答辩常见追问点）。')


def slide_video(prs):
    s = blank(prs)
    head(s, '3000 帧检测视频与交互演示', '交付视频每帧最多显示 3 个候选，对应工作点 K=3（Pd 0.923 / F1 0.614）')
    picture(s, 'demo_frame_trad.png', Inches(0.55), Inches(1.5), Inches(5.9), Inches(3.7))
    caption(s, '改进 V2（传统方法）', Inches(5.25), left=Inches(0.55), width=Inches(5.9))
    picture(s, 'demo_frame_rdian.png', Inches(6.9), Inches(1.5), Inches(5.9), Inches(3.7))
    caption(s, 'RDIAN（深度方法）', Inches(5.25), left=Inches(6.9), width=Inches(5.9))

    table(s, [
        ['交付物', '内容'],
        ['检测视频', 'classic/results/improved_full/detection_3000.mp4：3000 帧 / 10 fps / 5 分钟'],
        ['深度视频', 'shared/results/basicirstd_rdian/detection_3000.mp4：同样 3000 帧'],
        ['交互演示', 'deep/gui.py：RDIAN 与 改进V2/MPCM/Top-hat 四方法同窗切换，内置视频播放'],
    ], Inches(0.65), Inches(5.75), W - Inches(1.3), Inches(1.3),
        col_widths=[1.8, 9.2], font_size=11.5)
    notes(s, '现场播放 10~15 秒视频片段；如有需要可现场打开 GUI 演示。')


def slide_deep_design(prs):
    s = blank(prs)
    head(s, '深度学习对比实验：设计与工程适配', 'RDIAN：IRDST 数据集原论文方法（TGRS 2023），参数量仅 0.217M')
    table(s, [
        ['环节', '做法', '说明'],
        ['目的', '给“传统方法是否够用”提供客观参照', '不只报告自己的方法'],
        ['模型', 'RDIAN：感受野 + 方向注意力网络', '专为 IRDST 设计，轻量'],
        ['显存适配', 'batch 16 + bf16 混合精度', '4GB 显卡，峰值仅 1.5GB'],
        ['数值稳定', 'fp16 梯度溢出 → 改用 bf16', '避免优化器跳过更新'],
        ['散热控制', 'GPU 锁频 1200MHz', '温度 86℃→65℃，单轮 7.4→9.9 分钟'],
        ['训练', '40 epochs，Adagrad lr=0.005', '累计约 6.6 小时'],
        ['评估', '与改进 V2 同一套评估脚本', '目标级匹配距离 4 像素'],
    ], Inches(0.65), Inches(1.55), W - Inches(1.3), Inches(3.9),
        col_widths=[1.6, 4.6, 4.2], font_size=12.5, highlight=(4, 5))
    kpi(s, [('4 GB', '笔记本显存', ACCENT), ('1.5 GB', '训练峰值占用', GREEN),
            ('40', '训练轮次', DARK), ('6.6 h', '总训练时间', RED)],
        Inches(5.75), height=Inches(1.0))
    notes(s, '这页体现工程能力：受限硬件上完成 4 万帧深度模型训练，并解决 fp16 溢出与散热问题。')


def slide_deep_result(prs, m):
    trad, ep15, ep40 = m['trad'], m['ep15'], m['ep40']
    s = blank(prs)
    head(s, '深度学习对比结果', '统一口径，同一测试集 8,130 帧')
    table(s, [
        ['方法', '类型', '像素 Pd', 'Fa（×10⁻³）', '像素 F1', '目标级 Pd', '目标级 F1'],
        ['改进 V2', '传统（本组）', f"{trad['Pd_pixel']:.3f}", f"{trad['Fa_1e-3']:.3f}",
         f"{trad['F1']:.3f}", f"{trad['Pd_target']:.3f}", f"{trad['F1_target']:.3f}"],
        ['RDIAN ep15', '深度', f"{ep15['Pd_pixel']:.3f}", f"{ep15['Fa_1e-3']:.3f}",
         f"{ep15['F1']:.3f}", f"{ep15['Pd_target']:.3f}", f"{ep15['F1_target']:.3f}"],
        ['RDIAN ep40', '深度', f"{ep40['Pd_pixel']:.3f}", f"{ep40['Fa_1e-3']:.3f}",
         f"{ep40['F1']:.3f}", f"{ep40['Pd_target']:.3f}", f"{ep40['F1_target']:.3f}"],
    ], Inches(0.65), Inches(1.55), Inches(7.2), Inches(1.7),
        col_widths=[1.5, 1.6, 1.1, 1.3, 1.1, 1.2, 1.2], font_size=11, highlight=(2,))
    bullets(s, [
        '深度方法：“报得准”——虚警低 8.5 倍、目标级 F1 高 0.33',
        '传统方法：“用得起”——零训练、CPU 60~100 ms、完全可解释',
        '结论：深度上限更高，但需要 4 万帧标注 + 6.6 小时 GPU',
    ], left=Inches(0.65), width=Inches(7.0), top=Inches(3.45), height=Inches(3.0),
        size=13.5, spacing=7)
    picture(s, 'fig_pd_f1_tradeoff.png', Inches(8.05), Inches(1.55), Inches(4.85), Inches(3.5))
    caption(s, 'Pd–F1 权衡：深度方法整体更优', Inches(5.2),
            left=Inches(8.05), width=Inches(4.85), size=11)
    notes(s, '用统一口径客观说明两条路线差异，避免只夸自己。')


def slide_trv(prs):
    s = blank(prs)
    head(s, '深度支线的原创改进：TRV 免训练复核', '不改网络、不重新训练，只用自研响应为深度检出打分')
    table(s, [
        ['配置', '目标级 F1', 'Fa（×10⁻³）', '汇总精度'],
        ['RDIAN（开源基线）', '0.8415', '0.0171', '0.656'],
        ['+ TRV（τ=3）', '0.8606', '0.0167', '0.694'],
        ['+ TRV（τ=5）', '0.8627', '0.0159', '0.705'],
        ['+ TRV（τ=6）', '0.8603', '0.0125', '0.720'],
        ['并集融合（对照）', '0.4942', '0.1525', '0.160'],
    ], Inches(0.65), Inches(1.55), Inches(6.0), Inches(2.1),
        col_widths=[2.4, 1.3, 1.4, 1.2], font_size=11, highlight=(3, 4))
    picture(s, 'fig_fusion.png', Inches(0.65), Inches(3.75), Inches(6.0), Inches(2.7))
    caption(s, 'τ 扫描曲线与方案对比（全量 8,130 帧）', Inches(6.55),
            left=Inches(0.65), width=Inches(6.0), size=10.5)
    bullets(s, [
        '做法：对 RDIAN 每个检出连通域，计算改进 V2 归一化响应的峰值 s',
        ('s ≥ τ 保留，否则剔除；无需任何额外训练数据', 1),
        '效果：τ=5 时目标级 F1 0.8415 → 0.8627（+2.1pp），误检 4228 → 3350（−21%）',
        'τ=6 更均衡：F1 +1.9pp 且虚警降低 27%，精度 0.656 → 0.720',
        '对照：并集融合（传统补进 RDIAN）F1 掉到 0.49 —— 方向错了',
        ('说明传统方法应作“过滤器”而非“补充器”', 1),
    ], left=Inches(6.95), width=Inches(5.9), top=Inches(1.6), height=Inches(5.3),
        size=14, spacing=10)
    notes(s, '本页回答“是否只调用了开源模型”：网络未改，但复核模块是本组提出的，'
             '且带来可量化的 +2.1pp F1 / −27% 虚警。')


def slide_operating(prs):
    s = blank(prs)
    head(s, '召回–精度工作点分析', '目标级 F1 0.515 不是上限，而是可调工作点之一')
    table(s, [
        ['每帧候选数 K', '目标级 Pd', '目标级 F1', '像素 F1', 'Fa×10⁻³'],
        ['1', '0.825', '0.829', '0.597', '0.015'],
        ['2', '0.899', '0.684', '0.510', '0.034'],
        ['3', '0.923', '0.614', '0.466', '0.049'],
        ['5', '0.939', '0.556', '0.429', '0.072'],
        ['50（主配置）', '0.958', '0.515', '0.399', '0.145'],
    ], Inches(0.65), Inches(1.55), Inches(5.9), Inches(2.2),
        col_widths=[1.7, 1.1, 1.1, 1.0, 1.2], font_size=11.5, highlight=(5,))
    picture(s, 'fig_operating_curve.png', Inches(0.65), Inches(3.95), Inches(5.9), Inches(3.3))
    bullets(s, [
        '主配置每帧报 6 个候选、约 5 个是误报 → 精度仅 0.165',
        '这是 k=3.0 低阈值刻意选择的高召回策略（不漏弱目标）',
        'K=1 时 F1 0.829，与 RDIAN（0.842）仅差 0.013',
        'K=50 时召回 0.958，与 RDIAN（0.966）仅差 0.008',
        '部署建议：预警取 K=50（高召回），确认取 K=1（高精度）',
    ], left=Inches(6.85), width=Inches(5.9), top=Inches(1.6), height=Inches(5.4),
        size=13.5, spacing=9)
    notes(s, '把“F1 低”的质疑转换为工作点分析：同一算法 5 个可部署工作点。')


def slide_convergence(prs):
    s = blank(prs)
    head(s, '训练收敛性分析', '损失快速收敛，第 15 轮后指标基本饱和')
    picture(s, 'fig_rdian_training.png', Inches(0.5), Inches(1.4), W - Inches(1.0), Inches(3.9))
    bullets(s, [
        '训练损失从 0.991 收敛到 0.367，前 10 轮下降最快',
        'ep15 vs ep40：F1 反而下降（像素 0.721→0.713，目标级 0.867→0.842），预测数 11,487→12,282',
        '说明继续训练主要在牺牲精确率换取微小召回提升，40 轮已足够；训练成本可进一步压缩',
    ], top=Inches(5.45), height=Inches(1.8), size=14, spacing=6)
    notes(s, '体现实验设计能力：不仅训练，还分析了何时该停。')


def slide_conclusion(prs):
    s = blank(prs)
    head(s, '结论与展望')
    section_chip(s, '主要结论', Inches(0.65), Inches(1.45), DARK, Inches(2.0))
    bullets(s, [
        '提出改进 V2（6 项改进），在 IRDST 全量 8,130 帧上目标级 Pd 0.958、Fa 0.145×10⁻³',
        '相对 MPCM：Fa 降低 13.3 倍、像素 F1 提升约 19 倍；消融验证每个模块作用',
        '提供 K=1~50 的工作点曲线，可按场景在高召回/高精度之间切换',
        '补充深度对照：RDIAN 虚警更低、F1 更高，但需 4 万帧标注与 6.6 小时 GPU',
    ], left=Inches(0.65), width=Inches(7.3), top=Inches(1.95), height=Inches(2.4),
        size=13.5, spacing=6)

    section_chip(s, '不足与展望', Inches(8.25), Inches(1.45), ACCENT, Inches(2.0))
    bullets(s, [
        '云边缘、亮背景仍有虚警 → 引入帧间时序一致性',
        '极低对比度目标漏检 → 形状/对比度二次判别',
        '传统方法可生成伪标签，降低深度模型标注成本',
        '两条路线可融合：传统候选 + 轻量网络复核',
    ], left=Inches(8.25), width=Inches(4.5), top=Inches(1.95), height=Inches(2.4),
        size=12.5, spacing=5)

    kpi(s, [('0.958', '目标级 Pd', GREEN), ('0.145×10⁻³', '虚警率 Fa', ACCENT),
            ('13.3×', 'Fa 较 MPCM 下降', RED), ('0.829', 'K=1 时目标级 F1', DARK)],
        Inches(4.75), height=Inches(1.05))
    caption(s, '代码、指标、视频、报告与 PPT 均已随项目提交，全部结果可一键复现',
            Inches(6.35), size=13)
    notes(s, '结尾 30 秒：先讲结论，再讲不足（主动承认），最后给展望。')


def slide_team(prs):
    s = blank(prs)
    head(s, '小组分工与致谢', '按课程要求标注每人具体分工，作为个人评分依据')
    table(s, [
        ['序号', '分工内容', '评分维度', '成员'],
        ['①', '算法实现与代码开发（改进 V2、深度对比实验）', '有效性、充分性', '马宏宇、王忠晖'],
        ['②', '消融实验、评价指标与工作点分析', '充分性', '刘卓杰、杨婷'],
        ['③', '文献调研、创新点提出与报告撰写', '创新性、完整性', '唐锐'],
        ['④', 'PPT 制作、汇报与答辩', '演讲水平', '王思茜'],
    ], Inches(0.75), Inches(1.6), W - Inches(1.5), Inches(2.5),
        col_widths=[0.8, 5.6, 2.4, 2.4], font_size=13.5, highlight=(1, 2))

    bullets(s, [
        '交付清单：',
        ('代码：classic/（算法/脚本/传统 GUI）、deep/（RDIAN 深度）、shared/（联合实验）', 1),
        ('结果：3000 帧检测视频 ×2、指标 CSV、消融与工作点曲线、6 张场景图', 1),
        ('文档：课程设计报告、答辩 PPT（24 页）、文献调研、改进说明', 1),
    ], top=Inches(4.4), height=Inches(1.8), size=13.5, spacing=6)

    thanks = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.75), Inches(6.25),
                                W - Inches(1.5), Inches(0.6))
    thanks.fill.solid(); thanks.fill.fore_color.rgb = LIGHT
    thanks.line.color.rgb = ACCENT; thanks.line.width = Pt(1.0)
    thanks.adjustments[0] = 0.2
    p = thanks.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = '感谢老师的指导与同学们的协作，欢迎批评指正！'
    r.font.size = Pt(16); r.font.bold = True; r.font.name = FONT; r.font.color.rgb = DARK
    notes(s, '答辩问题预案见 docs/PPT大纲.md。')


# ---------------- 入口 ----------------
def main():
    m = load_metrics()
    refresh_demo_frames()
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    slide_cover(prs)
    slide_toc(prs)
    slide_background(prs)
    slide_requirement(prs, m['trad'])
    slide_dataset(prs)
    slide_metrics(prs)
    slide_related(prs)
    slide_tophat(prs)
    slide_mpcm(prs)
    slide_pipeline(prs)
    slide_improve_a(prs)
    slide_improve_b(prs)
    slide_setup(prs)
    slide_results(prs)
    slide_ablation(prs)
    slide_scenes(prs)
    slide_failures(prs)
    slide_video(prs)
    slide_deep_design(prs)
    slide_deep_result(prs, m)
    slide_trv(prs)
    slide_operating(prs)
    slide_convergence(prs)
    slide_conclusion(prs)
    slide_team(prs)

    prs.save(OUT)
    print(f'PPT 已生成: {OUT}')
    print(f'共 {len(prs.slides._sldIdLst)} 页')


if __name__ == '__main__':
    main()


