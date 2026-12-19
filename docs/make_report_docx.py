# -*- coding: utf-8 -*-
"""生成课程设计完整报告（Word，高质量版）。

- 英文 Times New Roman / 中文宋体，正文两端对齐，图片居中
- 公式使用 Word 公式编辑器（OMML）
- 自动目录（TOC 域，Word 中更新域生成）
- 表格内容居中
- 知识点分节配图、失败案例附图详细分析
- 核心代码附录、真实参考文献
"""
from __future__ import annotations

import os
import re
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ROW_HEIGHT_RULE, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "docs" / "report_figures"
CP = ROOT / "classic" / "results" / "course_points"
OUT = ROOT / "docs" / "课程设计报告_红外弱小目标检测.docx"

CN_FONT = "宋体"
HEAD_FONT = "黑体"
CODE_FONT = "Consolas"

M_NS = (
    'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
)


def set_run(run, name=CN_FONT, size=10.5, bold=None, color=None):
    run.font.name = "Times New Roman"
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:ascii"), "Times New Roman")
    rfonts.set(qn("w:hAnsi"), "Times New Roman")
    rfonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color


def _clear_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for tag in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{tag}")
        el.set(qn("w:val"), "nil")
        borders.append(el)
    tblPr.append(borders)


def _set_cell_margins(cell, top=0, bottom=0, left=45, right=45):
    tcPr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for tag, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{tag}")
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tcPr.append(mar)


def _set_cell_bottom_border(cell, sz=10):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(sz))
    bottom.set(qn("w:space"), "0")
    bottom.set(qn("w:color"), "000000")
    borders.append(bottom)
    tcPr.append(borders)


def para(doc, text, size=12, bold=False, align=None, first_indent=True, space_after=4):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.5
    if first_indent:
        p.paragraph_format.first_line_indent = Pt(21)
    p.alignment = align if align is not None else WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(text)
    set_run(r, CN_FONT, size, bold)
    return p


def heading(doc, text, level):
    h = doc.add_heading(level=level)
    r = h.add_run(text)
    set_run(r, HEAD_FONT, {0: 20, 1: 15, 2: 12.5, 3: 11}[level], True,
            RGBColor(0x1F, 0x1F, 0x1F) if level > 0 else RGBColor(0x1F, 0x4E, 0x79))
    return h


def figure(doc, path: Path, caption, width_cm=15.5):
    if not path.exists():
        para(doc, f"[缺图: {path.name}]", bold=True)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    r = cap.add_run(caption)
    set_run(r, CN_FONT, 10, False, RGBColor(0x59, 0x59, 0x59))


def table(doc, headers, rows, widths=None, font_size=10, caption=None):
    if caption:
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(2)
        r = cap.add_run(caption)
        set_run(r, CN_FONT, 9, True)
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = ""
        rr = c.paragraphs[0].add_run(h)
        set_run(rr, CN_FONT, font_size, True)
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            rr = cells[i].paragraphs[0].add_run(str(v))
            set_run(rr, CN_FONT, font_size)
            cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)
    return t


_FORMULA_IDX = [0]


def formula(doc, inner: str):
    _FORMULA_IDX[0] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(4)
    pf = p.paragraph_format
    pf.tab_stops.add_tab_stop(Cm(7.75), WD_TAB_ALIGNMENT.CENTER)
    pf.tab_stops.add_tab_stop(Cm(15.0), WD_TAB_ALIGNMENT.RIGHT)
    r1 = p.add_run("\t")
    set_run(r1, CN_FONT, 12)
    p._p.append(parse_xml(f"<m:oMath {M_NS}>{inner}</m:oMath>"))
    r2 = p.add_run(f"\t({_FORMULA_IDX[0]})")
    set_run(r2, CN_FONT, 12)


def _r(text: str, size_half: int = 24) -> str:
    """生成 OMML run，字号 size_half（半磅），默认 12pt（与正文一致）。"""
    return (
        f'<m:r><m:rPr><w:rPr><w:sz w:val="{size_half}"/><w:szCs w:val="{size_half}"/></w:rPr></m:rPr>'
        f'<m:t xml:space="preserve">{text}</m:t></m:r>'
    )


def _sub(e: str, sub: str) -> str:
    if not e:
        e = " "
    return f"<m:sSub><m:e>{_r(e)}</m:e><m:sub>{_r(sub)}</m:sub></m:sSub>"


def _subsup(e: str, sub: str, sup: str) -> str:
    return (
        f"<m:sSubSup><m:e>{_r(e)}</m:e>"
        f"<m:sub>{_r(sub)}</m:sub><m:sup>{_r(sup)}</m:sup></m:sSubSup>"
    )


def _frac(num: str, den: str) -> str:
    return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def _sup(e: str, sup: str) -> str:
    return f"<m:sSup><m:e>{_r(e)}</m:e><m:sup>{_r(sup)}</m:sup></m:sSup>"


def _sup_x(inner_e: str, sup: str) -> str:
    return f"<m:sSup><m:e>{inner_e}</m:e><m:sup>{_r(sup)}</m:sup></m:sSup>"


def toc(doc):
    p = doc.add_paragraph()
    fld = parse_xml(
        '<w:fldSimple %s w:instr=" TOC \\o &quot;1-3&quot; \\h \\z \\u ">'
        "<w:r><w:t>目录：请在 Word 中右键此处 →“更新域”生成</w:t></w:r>"
        "</w:fldSimple>" % nsdecls("w")
    )
    p._p.append(fld)
    doc.add_page_break()


def code_block(doc, code: str, size=9):
    for line in code.rstrip("\n").split("\n"):
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.left_indent = Cm(0.3)
        r = p.add_run(line if line.strip() else " ")
        set_run(r, CODE_FONT, size, False, RGBColor(0x22, 0x22, 0x22))


def build():
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Cm(2.1)
        sec.bottom_margin = Cm(2.1)
        sec.left_margin = Cm(2.5)
        sec.right_margin = Cm(2.5)
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), CN_FONT)

    # ===== 封面 =====
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(30)
    p.paragraph_format.space_after = Pt(8)
    logo = FIG / "ucas_logo_h.png"
    if logo.exists():
        p.add_run().add_picture(str(logo), width=Cm(13.0))
    for _ in range(2):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run("智能图像处理")
    set_run(r, HEAD_FONT, 36, False, RGBColor(0x1F, 0x1F, 0x1F))
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("课程设计")
    set_run(r, HEAD_FONT, 36, False, RGBColor(0x1F, 0x1F, 0x1F))
    for _ in range(2):
        doc.add_paragraph()
    # 题目名称（参考格式：冒号后题目带通长下划线，分两行左对齐）
    tt = doc.add_table(rows=2, cols=2)
    tt.alignment = WD_TABLE_ALIGNMENT.CENTER
    tt.autofit = False
    _clear_table_borders(tt)
    tt.columns[0].width = Cm(4.6)
    tt.columns[1].width = Cm(11.4)
    tt.cell(0, 0).width = Cm(4.6)
    tt.cell(0, 1).width = Cm(11.4)
    tt.cell(1, 0).width = Cm(4.6)
    tt.cell(1, 1).width = Cm(11.4)

    def _fill_title_cell(cell, text, border=False):
        _set_cell_margins(cell, top=0, bottom=0, left=45, right=45)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.BOTTOM
        cp = cell.paragraphs[0]
        cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        cp.paragraph_format.space_before = Pt(0)
        cp.paragraph_format.space_after = Pt(0)
        cp.paragraph_format.line_spacing = 1.15
        rr = cp.add_run(text)
        set_run(rr, CN_FONT, 24, False)
        if border:
            _set_cell_bottom_border(cell, sz=10)

    _fill_title_cell(tt.cell(0, 0), "题目名称：")
    _fill_title_cell(tt.cell(0, 1), "红外弱小目标检测", border=True)
    merged = tt.cell(1, 0).merge(tt.cell(1, 1))
    merged.width = Cm(16.0)
    _fill_title_cell(merged, "及其多尺度融合改进算法", border=True)
    for _ in range(2):
        doc.add_paragraph()
    # 小组信息表（参考样式：组号 / 成员姓名）
    t = doc.add_table(rows=2, cols=2)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    members = "马宏宇、杨婷、王忠晖、刘卓杰、王思茜、唐锐".split("、")
    info_rows = [
        ("组号", "6"),
        ("成员姓名", ["、".join(members[:3]), "、".join(members[3:])]),
    ]
    row_heights = [Cm(1.0), Cm(1.6)]
    for i, (k, v) in enumerate(info_rows):
        t.rows[i].height = row_heights[i]
        t.rows[i].height_rule = WD_ROW_HEIGHT_RULE.AT_LEAST
        for j, text in enumerate((k, v)):
            c = t.rows[i].cells[j]
            c.text = ""
            c.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            lines = text if isinstance(text, list) else [text]
            for li, line in enumerate(lines):
                cp = c.paragraphs[0] if li == 0 else c.add_paragraph()
                rr = cp.add_run(line)
                set_run(rr, CN_FONT, 16)
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cp.paragraph_format.space_before = Pt(0)
                cp.paragraph_format.space_after = Pt(0)
    t.columns[0].width = Cm(3.6)
    t.columns[1].width = Cm(12.0)
    for row in t.rows:
        row.cells[0].width = Cm(3.6)
        row.cells[1].width = Cm(12.0)
    for _ in range(4):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("二〇二六年十二月")
    set_run(r, CN_FONT, 15, False)
    doc.add_page_break()

    # ===== 目录 =====
    heading(doc, "目  录", 0)
    toc(doc)

    # ===== 摘要 =====
    heading(doc, "摘要", 1)
    para(doc,
         "红外弱小目标检测在安防监控、预警探测与遥感等领域具有重要应用价值。弱小目标"
         "（小于 9×9 像素）对比度低、特征少，在复杂背景下容易漏检并产生大量虚警。本文在传统方法"
         "框架下提出一种改进的检测算法：以多尺度局部对比度（MPCM）与形态学顶帽变换（Top-hat）"
         "为基础，通过响应融合、局部归一化（CFAR 思想）、自适应阈值与自适应候选筛选，实现弱目标"
         "增强与背景杂波抑制。在 IRDST 真实子集的 8,130 帧测试集上，目标级检出率（Pd）达到 95.8%，"
         "像素级虚警率（Fa）为 0.145×10⁻³，像素级 F1 为 0.399，目标级 F1 为 0.515；"
         "相较 MPCM 基线，目标级检出率提高 1.8 个百分点，"
         "虚警降低约 13.3 倍。A/B/C/D 四组消融实验量化了融合、归一化与自适应筛选的贡献。"
         "项目另制作了 3,000 帧检测结果视频，并实现了可视化演示系统，覆盖课程中 6 个知识点。"
         "为对比传统方法与深度方法，本文在 4GB 显存条件下复现并训练深度基线 RDIAN"
         "（40 轮，约 6.6 小时），统一口径下其目标级 F1 为 0.842、虚警率 0.017×10⁻³，"
         "优于本文方法但需 4 万帧标注与 GPU 训练；在此基础上本文提出免训练的传统响应复核模块"
         "（TRV）：τ=5 时目标级 F1 提升至 0.863，τ=6 时虚警降低 27%。"
         "此外，本文给出 K=1~50 的召回–精度工作点曲线，展示了该方法可调的工作点范围。")
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    r = p.add_run("关键词：")
    set_run(r, CN_FONT, 10.5, True)
    r = p.add_run("红外弱小目标检测；MPCM；Top-hat；局部归一化；自适应筛选；IRDST")
    set_run(r, CN_FONT, 10.5)

    # ===== 1 引言 =====
    heading(doc, "1 引言", 1)
    heading(doc, "1.1 研究背景与意义", 2)
    para(doc,
         "红外成像依靠目标与背景的温差成像，具有全天时工作、隐蔽性好、抗干扰能力强等优点，"
         "广泛用于军事预警、边海防监控、无人机侦察与灾害监测。在这些场景中，目标往往距离远、"
         "成像面积小、信噪比低，表现为弱小目标：像素面积小（通常小于 9×9）、没有纹理与形状信息、"
         "与背景灰度差异微弱。弱小目标检测因此成为红外图像处理中的经典难题[14,15]。")
    para(doc,
         "弱小目标检测的核心挑战有四：目标小且无纹理，缺少可区分特征；信噪比低，目标容易淹没在"
         "背景噪声中；复杂背景（云层、地物、建筑边缘）产生大量高对比度虚警；机载与星载场景对"
         "算法复杂度与实时性有约束。在传统方法框架内有效抑制复杂背景虚警、同时保住弱目标检出率，"
         "是本文研究的出发点。")
    heading(doc, "1.2 任务与路线选择", 2)
    para(doc,
         "课程设计题目要求：针对弱目标（<9×9 像素）设计算法模型（传统方法或深度学习方法均可），"
         "提出改进策略，在 IRDST 数据集上进行测试，给出定量评价结果和不少于 3000 张图片检测结果"
         "（以视频形式给出）。")
    para(doc,
         "本文选择传统方法路线，基于三点考虑。第一，实验平台为 RTX 3050 Laptop（4GB 显存），"
         "而主流红外小目标网络（如 ACM[5]、SSTNet[10]）在原文中采用 24GB 级显存训练，"
         "本地环境难以完整复现其训练过程。第二，传统方法无需训练数据，"
         "参数物理意义明确，能够逐一分析每个改进组件的作用，消融实验可以给出清晰的因果证据。"
         "第三，组件级的改进设计便于在有限算力下完成验证与迭代。"
         "深度方法在第 4.11 节作为对照实验，并在第 5.2 节讨论后续扩展。")
    heading(doc, "1.3 本文工作与贡献", 2)
    para(doc,
         "本设计的工作包括四个方面。其一，复现 Top-hat 与 MPCM 两种典型传统方法，建立可复现的基线。"
         "其二，提出改进算法 V2，包含多尺度 MPCM 扩展、Top-hat 融合、局部归一化、自适应阈值、"
         "自适应候选筛选、形态学后处理共 6 项改进。其三，在 IRDST 全量测试集（8,130 帧）上完成"
         "定量评价，目标级 Pd 95.8%、像素级 Fa 0.145×10⁻³，并通过 A/B/C/D 四变体消融验证各组件贡献。"
         "其四，项目制作了 3,000 帧检测结果视频并实现了可视化演示系统，覆盖课程中灰度空间、频域空间、"
         "形态学滤波、边缘检测、图像分割、特征描述 6 个知识点。")

    heading(doc, "1.4 本组工作与开源基线的分工", 2)
    para(doc,
         "本设计使用公开数据集 IRDST 与两种公开传统方法作为基线，核心算法（改进 V2）与复核模块（TRV）"
         "由本组提出。表 1 列出各部分的来源与本组承担的工作。")
    table(doc,
          ["内容", "来源", "本组的具体工作"],
          [
              ["Top-hat、MPCM", "公开传统方法[1,2]", "复现为基线；统一阈值与评估口径"],
              ["改进算法 V2（P1–P6）", "本组提出", "6 项改进设计、参数网格搜索、A/B/C/D 消融、"
                                                   "K=1~50 工作点分析"],
              ["RDIAN 网络结构", "公开论文[9]与 BasicIRSTD 实现", "未修改网络；完成 4GB 显存适配"
                                                             "（bf16 混合精度、batch 与锁频）与 40 轮训练"],
              ["TRV 复核模块", "本组提出", "用自研方法的归一化响应为深度检出打分，免训练提升"
                                          "目标级 F1 2.1 个百分点"],
              ["评测、可视化与演示", "本组实现", "统一评估脚本、失败案例归类、GUI 与检测视频"],
          ],
          widths=[3.6, 4.4, 7.0], font_size=9,
          caption="表 1  公开内容与本组工作的分工")
    para(doc,
         "第 4.11 节以 RDIAN 作为深度对照，量化传统方法与深度方法的性能差距及代价；"
         "第 4.12 节在此基础上提出基于本组传统响应的 TRV 复核模块。")

    # ===== 2 相关工作 =====
    heading(doc, "2 相关工作", 1)
    heading(doc, "2.1 传统检测方法", 2)
    para(doc,
         "传统方法可分为四类。背景抑制类以 Top-hat 为代表[1]：用形态学开运算估计背景，原图减背景"
         "突出小目标；中值/均值滤波、高斯差分（DoG）同属此类，优点是简单快速，缺点是对云边缘等"
         "复杂结构抑制不足。人类视觉对比度类以 LCM、MPCM、RLCM、TLLCM 为代表[2,3]，利用“目标局部"
         "比周围亮”的特性构造对比度度量，其中 MPCM 通过多尺度 patch 比较，对弱小目标较为敏感，"
         "但复杂背景下虚警偏高。低秩稀疏分解类（IPI、NRAM）[4] 把图像块堆叠后做低秩与稀疏分解，"
         "杂波抑制能力强但计算量大。多帧/运动信息类利用目标轨迹与背景运动的差异，"
         "适用于连续序列而不适用于打乱排列的单帧数据。")
    heading(doc, "2.2 深度学习方法", 2)
    para(doc,
         "2019 年后，红外小目标检测逐渐转向深度学习。分割类方法包括 ACM（非对称上下文调制）[5]、"
         "ISNet（形状先验）[6]、ISTDU-Net、UIU-Net[7]、DNANet[8]、AGPCNet、SSTNet（跨切片时空网络）[10] 等；"
         "检测类方法多基于 YOLO 系列针对小目标做改进。2024 至 2025 年出现了面向频域融合[11]、"
         "单点标注回归[12]、多分支互引导[13]等新方法；SSTNet 在 IRDST 上刷新了多项指标[10]。"
         "深度方法在公开数据集上指标更高，但依赖大规模训练数据、对显存要求高、可解释性弱。"
         "本文以传统方法为主线，将深度方法作为对照实验（第 4.11 节）与后续扩展方向。")
    heading(doc, "2.3 数据集与评价指标", 2)
    para(doc,
         "IRDST（Infrared Dim Small Target）是北航发布的大规模红外弱小目标数据集[9]，"
         "包含 40,650 帧真实场景数据（85 个场景）与 102,077 帧仿真数据（317 个场景），"
         "提供像素级掩码、边界框与中心点三类标注。本文使用其真实子集，训练集 32,523 帧、"
         "测试集 8,130 帧，图像尺寸 720×480。IRSTD-1K、NUAA-SIRST、NUDT-SIRST 三个补充数据集上"
         "仅评测传统基线，改进算法的跨数据集验证列为未来工作。评价指标包括"
         "像素级检测率、虚警率、F1 分数与目标级检测率。")

    # ===== 3 方法 =====
    heading(doc, "3 方法", 1)
    heading(doc, "3.1 基线方法", 2)
    para(doc,
         "基线选择 Top-hat 变换与 MPCM 两种代表性方法：前者代表形态学背景抑制路线，"
         "后者代表局部对比度增强路线，二者也是红外弱小目标检测文献中最常用的对比基线。")
    heading(doc, "3.1.1 Top-hat 变换", 3)
    para(doc,
         "Top-hat 变换先估计背景再相减。设输入图像为 I、结构元为 B，开运算（先腐蚀后膨胀）"
         "估计出缓慢变化的背景，顶帽响应为原图与开运算结果之差：")
    formula(doc, _r("T(x,y)=I(x,y)−(I∘B)(x,y)"))
    para(doc,
         "式中 ∘ 表示形态学开运算。目标比背景亮且面积小于结构元时，开运算会抹去目标而保留背景，"
         "相减后目标被突出。随后对 T 做阈值分割并提取连通域。Top-hat 计算量小、实现简单，"
         "但开运算只沿结构元方向平滑，云边缘与建筑边缘的灰度突变会在顶帽响应中残留，形成大量虚警[1]。")
    heading(doc, "3.1.2 MPCM 多尺度局部对比度", 3)
    para(doc,
         "MPCM 利用“目标比周围邻域亮”的特性。把图像划分为 3×3 的 patch 网格，中心 patch 与"
         "周围 8 个 patch 比较，取 8 个对比度的最小值（中心必须比所有邻居亮才响应强），"
         "多尺度取最大：")
    formula(
        doc,
        _r("C(x,y)=max") + _sub("", "s") + _r(" min") + _sub("", "i=1..8")
        + _r("[") + _subsup("m", "0", "s") + _r("(x,y)−") + _subsup("m", "i", "s")
        + _r("(x,y)]"),
    )
    para(doc,
         "式中 m₀ˢ 为中心 patch 在尺度 s 下的均值，mᵢˢ 为第 i 个邻居 patch 的均值。"
         "MPCM 对弱小目标敏感，但云层、树丛中局部对比度同样较大，固定尺度无法同时覆盖 "
         "1~2 像素与 5 像素以上的目标，单纯阈值分割会带来较多虚警[2,3]。图 1 给出两种基线的原理示意。")
    figure(doc, FIG / "fig1_baseline.png",
           "图 1  传统基线原理示意：(a)~(c) Top-hat 的背景估计与响应；(d) MPCM 的 3×3 patch 对比", 16.0)
    heading(doc, "3.2 改进算法 V2", 2)
    para(doc, "改进算法在基线基础上引入 6 项改动，整体流程如图 2 所示。")
    figure(doc, FIG / "fig2_flow.png", "图 2  改进算法 V2 流程图", 10.0)
    para(doc,
         "（1）多尺度 MPCM 加入 scale=1。原实现使用尺度 2、3、5，对 1~2 像素的极弱小目标响应不足；"
         "扩展为 1、2、3、5 后，最小尺度覆盖此类目标，降低漏检。")
    para(doc,
         "（2）Top-hat 响应融合。MPCM 对弱目标敏感但易受云边缘干扰，Top-hat 对孤立目标干净；"
         "两路响应均以灰度差为单位、量纲一致，直接逐像素取最大值融合。对照实验（600 帧）显示，先做 z-score 标准化再融合会削弱弱目标响应（目标级 Pd 从 0.954 降至 0.937、Fa 从 0.143×10⁻³ 升至 0.334×10⁻³），因此采用直接取最大值。")
    para(doc,
         "（3）局部归一化。对融合响应做局部均值/标准差归一化：")
    formula(
        doc,
        _r("C=") + _frac(
            _r("R−") + _sub("μ", "local"),
            _sub("σ", "local") + _r("+ε"),
        ),
    )
    para(doc,
         "其中 local 表示以当前像素为中心的局部窗口（win=31）。该操作以“相对周围亮”为判据，"
         "抑制云层、地物造成的大尺度起伏，同时为后续阈值提供稳定的响应分布。")
    para(doc,
         "（4）自适应阈值。在局部归一化响应 C 上取阈值 C > k（k=3.0），等价于原响应 "
         "R > μ_local + kσ_local（μ_local、σ_local 为 31×31 局部窗口的均值与标准差）。"
         "较宽松的阈值保留弱目标，数量控制交给后处理。")
    para(doc,
         "（5）自适应候选筛选。对阈值分割后的连通域按峰值响应排序，保留峰值不小于"
         "“最高峰值 × alpha”的候选（上限 50 个），alpha=0.6。与固定数量候选相比，"
         "目标多时自动多留、目标少时自动少留。")
    para(doc,
         "（6）形态学后处理。3×3 椭圆核开运算去除单像素噪声，连通域面积限制在 1~200 像素，"
         "剔除过大的云块与非目标结构。")
    heading(doc, "3.3 参数设置与复杂度", 2)
    para(doc,
         "最终配置：MPCM 尺度 (1,2,3,5)，Top-hat 结构元 9×9，局部归一化窗口 31，阈值系数 k=3.0，"
         "自适应筛选系数 alpha=0.6，候选上限 50，面积上限 200。在 i5-11400H CPU 上单帧"
         "（720×480）处理约 60~100 ms，主要开销在多尺度滤波与连通域分析；全量测试集 8,130 帧"
         "采用 8 进程并行评估约 4 分钟。算法不依赖训练，参数物理意义明确，便于解释与场景适配。")

    # ===== 4 实验 =====
    heading(doc, "4 实验", 1)
    heading(doc, "4.1 数据集与实验设置", 2)
    para(doc,
         "IRDST 的真实子集包含 40,650 帧、85 个真实场景。本文按 4:1 比例划分训练集与测试集："
         "训练集 32,523 帧用于参数扫描与验证，测试集 8,130 帧仅用于最终评价，二者无重叠。"
         "测试集标注统计：每帧 1 个目标的 7,919 帧、2 个目标的 211 帧（无空帧）；"
         "目标像素面积约 4~30 像素，绝大多数小于 9×9。数据示例如图 3 所示，"
         "目标仅占数个像素。")
    figure(doc, FIG / "fig3_dataset.png", "图 3  IRDST 数据集示例（图像 / 像素级掩码 / 目标局部放大）", 15.5)
    para(doc,
         "本文选用真实子集，原因有三：其一，任务针对真实红外场景，真实帧包含真实噪声、"
         "杂波与目标对比度分布，比仿真帧更能反映实际成像条件；其二，本文方法不需要训练数据，"
         "仿真数据对传统方法的验证价值有限；其三，8,130 帧测试集覆盖"
         " 85 个真实场景，能够支撑统计意义上的评价，同时使全量评估时间可控。")
    para(doc,
         "实验环境：Windows 11，Python 3.13，OpenCV 5.0，numpy 2.3，纯 CPU 运行。"
         "基线与改进算法使用相同的结构元与尺度：Top-hat 结构元 9×9，MPCM 尺度 (1,2,3,5)，"
         "均采用自适应阈值；改进算法按第 3.3 节配置。所有方法在同一批图像、同一评价口径下比较。")
    heading(doc, "4.2 评价指标", 2)
    para(doc,
         "像素级检测率统计被正确检出的目标像素比例：")
    formula(doc, _r("Pd=") + _frac(_r("TP"), _r("TP+FN")))
    para(doc, "虚警率统计每百万像素中的误报像素数：")
    formula(doc, _r("Fa=") + _frac(_r("FP"), _r("N") + _sub("", "pixels")))
    para(doc, "像素级 F1 分数综合检测率与准确率：")
    formula(doc, _r("F1=") + _r("2") + _frac(_r("P·R"), _r("P+R")))
    para(doc,
         "目标级检测率将预测连通域与真值连通域按中心距离匹配，当：")
    x_term = _sup_x(_r("(x−") + _sub("x", "0") + _r(")"), "2")
    y_term = _sup_x(_r("(y−") + _sub("y", "0") + _r(")"), "2")
    four = _sup_x(_r("4"), "2")
    formula(doc, x_term + _r("+") + y_term + _r("≤") + four)
    para(doc, "时视为命中（距离容差 4 像素）。目标级 F1 按 2TP/(2TP+FP+FN) 计算，"
         "其中 TP/FP/FN 为目标级匹配结果。Fa 越低、Pd 与 F1 越高，检测效果越好。")
    heading(doc, "4.3 定量结果", 2)
    para(doc,
         "在 IRDST 测试集全量 8,130 帧上的结果如表 2 与图 4 所示。改进算法目标级 Pd 达到 95.8%，"
         "虚警率仅 0.145×10⁻³；相比 MPCM 基线，Pd 提高 1.8 个百分点、Fa 降低约 13.3 倍、"
         "F1 从 0.021 提升到 0.399（约 19 倍）；相比 Top-hat 基线提升更为显著。"
         "目标级 F1 为 0.515（Top-hat 0.015、MPCM 0.010），说明改进算法在目标级上"
         "同时保持了较高的检出率与精确率。")
    table(doc,
          ["方法", "像素级 Pd", "Fa（×10⁻³）", "像素级 F1", "目标级 Pd", "目标级 F1"],
          [
              ["Top-hat", "0.369", "1.82", "0.017", "0.504", "0.015"],
              ["MPCM", "0.754", "1.92", "0.021", "0.940", "0.010"],
              ["改进 V2（本文）", "0.904", "0.145", "0.399", "0.958", "0.515"],
          ],
          widths=[3.8, 2.4, 2.4, 2.4, 2.3, 2.3],
          caption="表 2  IRDST 测试集全量 8,130 帧检测结果")
    figure(doc, FIG / "fig5_metrics.png", "图 4  基线 vs 改进的检测率与虚警率对比", 15.5)
    heading(doc, "4.4 检测效果可视化", 2)
    para(doc,
         "图 5 展示同一帧图像（00000004.png）上三种方法的检测结果。Top-hat 与 MPCM 在树丛、"
         "云边缘处产生大量虚警（分别为 24 个与 401 个检测框），改进算法通过融合与局部归一化"
         "仅保留真实目标（1 个检测框）。检测视频（3,000 帧）中红色方框为算法检测结果，"
         "绿色圆环为人工标注真值。")
    figure(doc, FIG / "fig4_compare.png",
           "图 5  同一帧检测结果对比（00000004.png；红框=检测，绿圈=真值）", 16.0)
    heading(doc, "4.5 消融实验", 2)
    para(doc,
         "为验证各改进组件的贡献，在测试集前 600 帧上设计四组消融配置：A 为 MPCM 加全局阈值；"
         "B 在 A 基础上加入局部归一化；C 再加入 Top-hat 融合；D 加入自适应候选筛选（完整算法）。"
         "结果如表 3 与图 6 所示。")
    table(doc,
          ["变体", "目标级 Pd", "Fa（×10⁻³）", "F1"],
          [
              ["A. MPCM + 全局阈值", "0.981", "3.14", "0.019"],
              ["B. + 局部归一化", "0.997", "2.83", "0.010"],
              ["C. + Top-hat 融合", "0.976", "0.351", "0.145"],
              ["D. + 自适应筛选（完整）", "0.954", "0.143", "0.397"],
          ],
          widths=[5.0, 2.8, 3.0, 2.8],
          caption="表 3  消融实验结果（600 帧）")
    figure(doc, FIG / "fig6_ablation.png", "图 6  消融实验：逐步加入改进组件", 14.5)
    para(doc,
         "消融结果表明：Top-hat 融合是降低虚警的关键，使 Fa 从 2.83×10⁻³ 量级降至 0.351×10⁻³，"
         "约降低 8 倍；自适应筛选在此基础上进一步压低虚警并提升 F1。单独使用局部归一化不能"
         "降低全局虚警（需要与融合配合），因此该组件放在融合之后。")
    para(doc,
         "D 的目标级 Pd（0.954）低于 A（0.981），两者处于不同的虚警水平：A 的 Fa 为 3.14×10⁻³，"
         "约为 D（0.143×10⁻³）的 22 倍。A 用很低的阈值保留全部"
         "候选，检出率与虚警同时升高；D 通过 alpha=0.6 的峰值相对筛选裁掉峰值低于最高峰 60% "
         "的弱候选，以检出率换取更低的虚警率。图 7 的阈值扫描曲线表明：A 的虚警下界为 "
         "3.14×10⁻³，达不到 D 的工作点；在 Fa=0.143×10⁻³ 上达到目标级 Pd 0.954 的只有改进算法。")
    heading(doc, "4.6 阈值敏感性与 ROC 分析", 2)
    para(doc,
         "本节基于测试集前 600 帧做阈值扫描（由 classic/scripts/make_roc.py 生成），样本范围与表 2 的全量 8,130 帧"
         "不同，指标数值略有差异。扫描范围：Top-hat 与 MPCM 为 k∈[2.0,5.5]，"
         "改进 V2 为 k∈[1.5,5.0]（alpha=0.6 固定），消融 A 为 k∈[3.0,7.5]；"
         "阈值分割方式与表 2 一致（自适应阈值 + 候选占比上限 0.2%）。曲线见图 7。")
    figure(doc, FIG / "fig8_roc.png",
           "图 7  阈值扫描的 Pd-Fa 曲线（左：像素级；右：目标级；曲线两端数字为 k 值）", 16.0)
    para(doc,
         "曲线显示，基线与改进算法的行为明显不同。在候选占比上限 0.2% 的约束下（表 2 的基线配置），"
         "Top-hat 与 MPCM 的指标几乎不随 k 变化：MPCM 在全部 k 上保持像素级 Pd 0.754、"
         "Fa 1.92×10⁻³，Top-hat 保持 Pd 0.366、Fa 约 1.8×10⁻³——基线的虚警水平由该上限决定，"
         "调节 k 无法把它降到改进算法的水平。改进算法的自适应筛选不设候选占比上限，曲线能反映 "
         "k 的权衡：k 从 1.5 增至 5.0 时，像素级 Pd 从 0.937 降至 0.724、Fa 从 0.448×10⁻³ 降至 "
         "0.017×10⁻³，k=3.0 为折中点（Pd 0.900、Fa 0.143×10⁻³）。消融 A（无上限的全局阈值）"
         "呈典型单调曲线：k=7.5 时 Fa 3.14×10⁻³、目标级 Pd 0.981；k=3.0 时 Fa 14.6×10⁻³、"
         "目标级 Pd 1.000。")
    para(doc,
         "该曲线也说明了消融 A 与完整算法的差异：消融 A 的虚警下界为 3.14×10⁻³（k=7.5），"
         "继续提高阈值也不能达到完整算法 0.143×10⁻³ 的工作点；完整算法在该虚警水平上"
         "达到目标级 Pd 0.954。")
    heading(doc, "4.7 检测视频", 2)
    para(doc,
         "按题目要求制作 3,000 帧检测结果视频（10 fps，720×480），视频中红框为算法检测结果、"
         "绿圈为真值标注，左上角显示帧号与检测数；为便于观看，展示时每帧最多保留 3 个候选"
         "（按响应峰值排序，对应 4.10 节的工作点 K=3：目标级 Pd 0.923、F1 0.614），"
         "指标评估使用完整候选。视频截图如图 8 所示。")
    figure(doc, FIG / "fig7_video.png", "图 8  3,000 帧检测视频截图（红框=检测，绿圈=真值；展示时每帧最多 3 个候选）", 15.0)
    heading(doc, "4.8 失败案例分析", 2)
    para(doc,
         "改进算法在两类场景下仍出现失败，图 9 与图 10 分别给出典型示例。")
    figure(doc, FIG / "fig_fail_cloud.png",
           "图 9  失败案例一：浓云背景（00000020.png）——真目标被检出，云边缘产生多个虚警", 15.5)
    para(doc,
         "案例一（图 9）：该帧为浓云背景，真值 2 个目标均被检出，但云层边缘的高对比度结构"
         "产生了额外虚警框。原因在于云边缘的局部对比度与目标相近，局部归一化后仍保持较高响应；"
         "自适应筛选以峰值为依据，无法区分“点状目标”与“片状云边缘”。"
         "这类虚警在浓云场景下会周期性出现，单帧内通常为 5~11 个候选。")
    figure(doc, FIG / "fig_fail_miss.png",
           "图 10  失败案例二：极弱目标漏检（00000053.png）——目标响应低于阈值，未被检出", 15.5)
    para(doc,
         "案例二（图 10）：该帧目标与背景的灰度差接近噪声水平，目标响应峰值低于阈值，"
         "未被检出。原因在于低对比度目标在局部归一化后响应仍然很弱，低于“均值 + 3σ”阈值；"
         "若降低阈值以保留此类目标，云边缘虚警会同步增加。这两个案例反映了传统单帧方法在"
         "“虚警——漏检”之间的固有取舍：云边缘虚警与极弱目标漏检无法通过单一阈值同时消除。"
         "可行的改进方向是多帧/时序关联（利用目标运动的连续性抑制随机杂波）或轻量卷积网络[14,15]"
         "对候选做二次验证（区分点状目标与云边缘），后者需要训练数据与额外算力。")
    heading(doc, "4.9 课程知识点的应用", 2)
    para(doc,
         "本设计覆盖课程中的 6 个知识点，下面逐一说明其在本方法中的具体作用，"
         "并给出对应的可视化结果。")
    knowledge = [
        ("4.9.1 灰度空间与图像增强",
         "01_gray.png",
         "红外图像为单通道灰度图，检测全程在灰度空间完成。直方图均衡用于观察目标与背景的"
         "灰度分布差异，验证小目标灰度集中在高端尾部的特点。均衡会同时放大云噪声，因此本文"
         "只采用其统计结论：目标像素灰度明显高于背景均值，"
         "这是“均值 + kσ”阈值可行的前提。"),
        ("4.9.2 频域空间",
         "02_frequency.png",
         "对图像做二维傅里叶变换后，低频对应云层等大尺度起伏，高频对应目标与噪声。"
         "频域高通滤波可以抑制低频背景、突出小目标，其结果与 Top-hat 响应高度一致，"
         "从频域角度解释了形态学背景抑制的有效性；同时说明高通滤波会把噪声一并放大，"
         "因此本文在空域采用多尺度对比度与形态学组合完成背景抑制。"),
        ("4.9.3 形态学滤波",
         "03_morphology.png",
         "Top-hat 是改进算法的核心组件：开运算估计背景、相减突出小目标。结构元尺寸（9×9）"
         "决定了能保留的最大目标尺度，过小会漏掉较大目标，过大会引入云边缘。本文通过实验"
         "选择 9×9，并将其与 MPCM 融合以弥补单一路径的不足。"),
        ("4.9.4 边缘检测",
         "04_edge.png",
         "Sobel 与 Laplacian 分别提取一阶与二阶边缘。弱小目标没有明显边缘，边缘检测响应主要"
         "来自云层与地物轮廓，无法直接用于目标定位；这说明弱小目标检测更适合采用“局部对比度”"
         "特征，也是本文以 MPCM 与 Top-hat 为主体的原因。"),
        ("4.9.5 图像分割",
         "05_segmentation.png",
         "阈值分割把连续响应图二值化：先按“均值 + 3σ”得到候选像素，再通过连通域分析"
         "把像素级候选组织为相互独立的目标候选，并用面积约束（≤200 像素）剔除大块杂波。"
         "分割阈值与连通域分析共同决定了检测的数量与位置，是流程中承上启下的一步。"),
        ("4.9.6 图像特征描述",
         "06_features.png",
         "对每个候选连通域计算峰值响应、面积与局部对比度等特征。本文用峰值响应作为"
         "自适应筛选的依据（保留峰值 ≥ 60% 最高峰值的候选），用面积约束排除杂波；"
         "特征描述将“像素集合”转化为“可排序的目标候选”，是实现低虚警的关键环节。"),
    ]
    for title, img, desc in knowledge:
        heading(doc, title, 3)
        figure(doc, CP / img, f"图 {11 + knowledge.index((title, img, desc))}  {title[5:]}示意", 12.5)
        para(doc, desc)

    # ===== 4.10 工作点分析 =====
    heading(doc, "4.10 召回–精度工作点分析", 2)
    para(doc,
         "表 2 中改进算法的主配置（k=3.0、alpha=0.6、每帧最多 50 个候选）是一个高召回工作点："
         "全量 8,130 帧上平均每帧输出 5.96 个候选，其中约 4.98 个为误报，"
         "因此目标级精度为 0.165、目标级 F1 为 0.515。固定 k=3.0 与 alpha=0.6，仅限制每帧保留的候选数 K，"
         "可得到不同的召回–精度工作点；本节对全量测试集重新评估，结果如表 4 与图 17 所示。")
    table(doc,
          ["每帧候选数 K", "目标级 Pd", "目标级 F1", "像素级 Pd", "像素级 F1", "Fa（×10⁻³）"],
          [
              ["1", "0.825", "0.829", "0.784", "0.597", "0.015"],
              ["2", "0.899", "0.684", "0.854", "0.510", "0.034"],
              ["3", "0.923", "0.614", "0.875", "0.466", "0.049"],
              ["5", "0.939", "0.556", "0.889", "0.429", "0.072"],
              ["50（主配置）", "0.958", "0.515", "0.904", "0.399", "0.145"],
          ],
          widths=[2.6, 2.2, 2.2, 2.2, 2.2, 2.4], font_size=9.5,
          caption="表 4  候选数 K 对检测性能的影响（全量 8,130 帧）")
    figure(doc, FIG / "fig11_operating.png",
           "图 17  改进算法的召回–F1 工作点曲线（星号为本组训练的两个深度基线）", 14.5)
    para(doc,
         "结果表明：随着 K 减小，虚警降低、精度提高而召回下降，F1 在 K=1 时达到最高 0.829，"
         "此时与深度基线 RDIAN（0.842）相差 0.013；K=50 时召回 0.958，与 RDIAN（0.966）"
         "相差 0.008。改进算法提供了一族可部署工作点："
         "预警类应用可选用 K=50 保证不漏检，确认类应用可选用 K=1 保证低误报。"
         "这一分析与 4.6 节的阈值扫描互为补充——前者调节空间维度的候选数量，后者调节响应阈值。")

    # ===== 4.11 深度学习对比 =====
    heading(doc, "4.11 深度学习对比实验", 2)
    para(doc,
         "为对比传统方法与深度方法，本文补充深度学习对照实验。选用 IRDST 数据集原论文方法 "
         "RDIAN[9]：该网络由感受野与方向注意力模块构成，参数量仅 0.217M，是当前针对 IRDST "
         "最具代表性的轻量方法。网络结构未作修改，实验工作集中在工程适配与统一评测："
         "（1）显存适配——训练平台为 RTX 3050 Laptop（4GB 显存），采用 batch 16 与 bf16 混合精度，"
         "实测训练峰值显存 3.5GB；（2）数值稳定——fp16 在部分批次出现梯度溢出，导致 GradScaler "
         "跳过优化器更新，改用数值范围与 fp32 一致的 bf16 后消除；（3）散热控制——GPU 锁频 1200MHz，"
         "温度由 86℃ 降至 65℃，单轮耗时由 7.4 分钟增至 9.9 分钟；（4）训练 40 轮，"
         "优化器 Adagrad（lr=0.005），累计约 6.6 小时；（5）评估脚本与本文方法完全一致，"
         "保证口径可比。")
    figure(doc, FIG / "fig12_training.png",
           "图 18  RDIAN 训练损失与快速验证集指标（800 帧）", 15.5)
    para(doc,
         "图 18 显示训练损失由 0.991 收敛到 0.367，第 15 轮后 mIoU 基本饱和。"
         "表 5 给出统一口径下的对比结果：RDIAN 的目标级 F1 为 0.842（第 40 轮），"
         "虚警率 0.017×10⁻³，均优于本文的传统方法；但其代价是 4 万帧标注数据、"
         "6.6 小时 GPU 训练与模型部署。第 15 轮与第 40 轮的对比表明，"
         "继续训练以精确率换取微小的召回提升：目标级 F1 由 0.867 降至 0.842，"
         "预测目标数由 11,487 增至 12,282。")
    table(doc,
          ["方法", "类型", "像素级 Pd", "Fa（×10⁻³）", "像素级 F1", "目标级 Pd", "目标级 F1"],
          [
              ["改进 V2（本文）", "传统", "0.904", "0.145", "0.399", "0.958", "0.515"],
              ["RDIAN（第 15 轮）", "深度", "0.886", "0.017", "0.721", "0.966", "0.867"],
              ["RDIAN（第 40 轮）", "深度", "0.888", "0.017", "0.713", "0.966", "0.842"],
          ],
          widths=[3.3, 1.7, 2.2, 2.2, 2.2, 2.2, 2.2], font_size=9,
          caption="表 5  传统方法与深度方法的统一口径对比（全量 8,130 帧）")
    figure(doc, FIG / "fig13_tradeoff.png",
           "图 19  检出率–F1 权衡：深度方法整体更优，但需训练成本", 11.0)
    para(doc,
         "图 19 显示，RDIAN 在检出率–F1 平面上位于改进算法的上方，即“既报得更全、也报得更准”。"
         "深度方法的上限更高，在具备标注数据与训练算力的条件下应优先选用；"
         "本文方法在零训练、CPU 实时、完全可解释的约束下达到了接近深度方法的检出率（0.958 对 0.966），"
         "在工程受限场景中具有明显的性价比优势。")

    # ===== 4.12 TRV 复核 =====
    heading(doc, "4.12 免训练复核改进（TRV）", 2)
    para(doc,
         "4.11 节的深度基线采用公开的 RDIAN 网络。本节提出传统响应复核模块（Traditional-Response Verification, TRV）："
         "利用 3.2 节算法的归一化响应图 C 为深度检出打分，在不重新训练网络的前提下过滤误报。"
         "具体做法是：对 RDIAN 输出的每个检出连通域 Ωi，计算其内部的响应峰值"
         " si = max p∈Ωi C(p)，")
    para(doc,
         "当 si ≥ τ 时保留该检出，否则剔除；τ 为可信度阈值。由于 C 是局部标准化响应，"
         "真实目标处的取值显著高于云边缘，因此该操作可以在保留目标的同时剔除部分误报。"
         "表 6 与图 20 给出全量测试集上的 τ 扫描结果，同时对比“并集融合”（传统候选 ∪ RDIAN 检出）。")
    table(doc,
          ["配置", "目标级 Pd", "目标级 F1", "像素级 F1", "Fa（×10⁻³）", "汇总精度"],
          [
              ["RDIAN（无复核）", "0.9657", "0.8415", "0.7133", "0.0171", "0.656"],
              ["RDIAN + TRV（τ=3）", "0.9651", "0.8606", "0.7183", "0.0167", "0.694"],
              ["RDIAN + TRV（τ=4）", "0.9645", "0.8621", "0.7189", "0.0165", "0.699"],
              ["RDIAN + TRV（τ=5）", "0.9611", "0.8627", "0.7191", "0.0159", "0.705"],
              ["RDIAN + TRV（τ=6）", "0.9487", "0.8603", "0.7201", "0.0125", "0.720"],
              ["RDIAN + TRV（τ=10）", "0.7617", "0.7394", "0.6069", "0.0065", "0.864"],
              ["并集融合（传统 ∪ RDIAN）", "0.9836", "0.4942", "0.3994", "0.1525", "0.160"],
          ],
          widths=[3.9, 2.2, 2.2, 2.2, 2.2, 1.9], font_size=9,
          caption="表 6  TRV 复核实验结果（全量 8,130 帧）")
    figure(doc, FIG / "fig14_fusion.png",
           "图 20  TRV 复核的 τ 扫描曲线与方案对比", 15.5)
    para(doc,
         "结果给出三点结论。第一，复核有效：τ=5 时目标级 F1 由 0.8415 提升至 0.8627"
         "（提高 2.1 个百分点），召回仅下降 0.5 个百分点，误检目标数由 4,228 降至 3,350（减少 21%）。"
         "第二，τ=6 是更好的工程折中：F1 提升 1.9 个百分点，同时 Fa 降低 27%"
         "（0.0171×10⁻³ 降至 0.0125×10⁻³），汇总精度由 0.656 提升至 0.720。"
         "第三，融合方向至关重要：若采用并集融合把传统候选补充进 RDIAN 结果，"
         "虽然召回升至 0.984，但 F1 骤降至 0.494、虚警升至 0.153×10⁻³，说明传统方法在"
         "当前配置下适合作为“过滤器”使用。")
    para(doc,
         "TRV 不依赖额外训练数据，仅在推理阶段增加一次传统响应计算"
         "（CPU 约 80 ms/帧），是对现有深度模型的零成本增强。"
         "其本质是用可解释的传统先验约束数据驱动的深度输出，"
         "为两条技术路线的融合提供了可行入口。")

    # ===== 5 结论 =====
    heading(doc, "5 结论与展望", 1)
    heading(doc, "5.1 结论", 2)
    para(doc,
         "本文针对红外弱小目标检测，在传统方法框架下提出融合多尺度对比度与形态学响应的改进算法，"
         "并引入局部归一化与自适应筛选。在 IRDST 全量测试集上，目标级检出率 95.8%，"
         "虚警率 0.145×10⁻³；相比 MPCM 基线检出率提高 1.8 个百分点、虚警降低约 13.3 倍；"
         "消融实验验证了融合、归一化与自适应筛选的作用。3,000 帧检测视频与可视化演示系统"
         "满足课程设计要求。结果表明：通过响应融合、局部归一化与自适应筛选，"
         "传统方法在不依赖训练的情况下同样可以取得有竞争力的检测性能，且算法可解释、部署成本低。")
    para(doc,
         "候选数 K 的扫描表明改进算法提供了一族工作点：K=1 时目标级 F1 达 0.829，与深度基线 RDIAN（0.842）相差 0.013；"
         "K=50 时召回 0.958，与 RDIAN（0.966）相差 0.008。深度对比实验表明 RDIAN 在"
         "检出率–F1 平面上整体更优（F1 0.842、Fa 0.017×10⁻³），代价是 4 万帧标注与 6.6 小时 "
         "GPU 训练；本文提出的免训练复核模块 TRV 可在不重训网络的条件下，在 τ=5 时把 RDIAN "
         "的目标级 F1 提升到 0.863，在 τ=6 时使虚警降低 27%，说明传统响应可以作为深度模型的有效先验约束。")
    heading(doc, "5.2 局限性与未来工作", 2)
    para(doc,
         "当前方法的局限有两方面：浓云背景下云边缘会产生虚警；极弱目标存在漏检（见第 4.8 节）。"
         "未来工作从三个方向展开：一是引入多帧时序信息（轨迹关联、时域中值）抑制随机杂波；"
         "二是把 4.12 节的 TRV 思路扩展为双向复核——不仅用传统响应过滤深度误报，"
         "也用深度置信度复核传统候选，形成互检机制；"
         "三是在 IRSTD-1K、NUAA-SIRST、NUDT-SIRST 等更多数据集上验证泛化性，"
         "并与 SSTNet[10]、频域融合方法[11]等近期深度方法进行对比。")

    # ===== 参考文献 =====
    heading(doc, "参考文献", 1)
    refs = [
        "[1] Bai X, Zhou F. Analysis of new top-hat transformation and the application for infrared dim small target detection[J]. Pattern Recognition, 2010, 43(6): 2145-2156.",
        "[2] Chen C L P, Li H, Wei Y, et al. A local contrast method for small infrared target detection[J]. IEEE Transactions on Geoscience and Remote Sensing, 2014, 52(1): 574-581.",
        "[3] Wei Y, You X, Li H. Multiscale patch-based contrast measure for small infrared target detection[J]. Pattern Recognition, 2016, 58: 216-226.",
        "[4] Gao C, Meng D, Yang Y, et al. Infrared patch-image model for small target detection in a single image[J]. IEEE Transactions on Image Processing, 2013, 22(12): 4996-5009.",
        "[5] Dai Y, Wu Y, Zhou F, et al. Asymmetric contextual modulation for infrared small target detection[C]//Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV). 2021: 950-959.",
        "[6] Zhang R, Xu H, Qin J, et al. ISNet: Shape matters for infrared small target detection[C]//Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). 2022: 877-886.",
        "[7] Wu X, Hong D, Chanussot J. UIU-Net: U-Net in U-Net for infrared small object detection[J]. IEEE Transactions on Image Processing, 2023, 32: 364-376.",
        "[8] Li B, Xiao C, Wang L, et al. Dense nested attention network for infrared small target detection[J]. IEEE Transactions on Image Processing, 2023, 32: 1745-1758.",
        "[9] Sun H, Bai J, Bai X. Receptive-field and direction induced attention network for infrared dim small target detection with a large-scale dataset IRDST[J]. IEEE Transactions on Geoscience and Remote Sensing, 2023, 61: 1-13.",
        "[10] Chen S, Ji L, Zhu J, et al. SSTNet: Sliced spatio-temporal network with cross-slice ConvLSTM for moving infrared dim-small target detection[J]. IEEE Transactions on Geoscience and Remote Sensing, 2024, 62: 1-12.",
        "[11] Zhu Y, Ma Y, Fan F, et al. Toward robust infrared small target detection via frequency and spatial feature fusion[J]. IEEE Transactions on Geoscience and Remote Sensing, 2025, 63.",
        "[12] Ni R, Wu J, Qiu Z, et al. Point-to-point regression: Accurate infrared small target detection with single-point annotation[J]. IEEE Transactions on Geoscience and Remote Sensing, 2025, 63.",
        "[13] Li Q, Zhang W, Lu W, et al. Multibranch mutual-guiding learning for infrared small target detection[J]. IEEE Transactions on Geoscience and Remote Sensing, 2025, 63: 1-10.",
        "[14] Kumar N, Singh P. Small and dim target detection in infrared imagery: A review, current techniques and future directions[J]. Neurocomputing, 2025, 630: 129640.",
        "[15] 郭立, 马浩杰, 李泽宇, 等. 红外弱小目标检测方法及研究进展[J]. 红外, 2025, 46(10): 1-20.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.left_indent = Cm(0.5)
        p.paragraph_format.first_line_indent = Cm(-0.5)
        r = p.add_run(ref)
        set_run(r, CN_FONT, 9.5)

    # ===== 附录 A 分工 =====
    heading(doc, "附录 A  小组分工表", 1)
    para(doc, "本组 6 人分工如下：")
    table(doc,
          ["序号", "分工内容", "评分维度", "成员"],
          [
              ["①", "算法实现与代码开发（改进 V2、TRV 复核、深度对比实验）", "有效性、充分性",
               "马宏宇、王忠晖"],
              ["②", "消融实验、评价指标与工作点分析", "充分性", "杨婷、刘卓杰"],
              ["③", "文献调研、创新点提出与报告撰写", "创新性、完整性", "唐锐、马宏宇"],
              ["④", "PPT 制作、汇报与答辩", "演讲水平", "王思茜、杨婷"],
          ],
          widths=[1.5, 7.6, 4.2, 2.7])

    # ===== 附录 B 复现 =====
    heading(doc, "附录 B  复现方式", 1)
    para(doc, "在项目根目录（ir_small_target）下执行以下命令（命令前的 cd classic / cd deep / cd shared 用于切换工作目录），也可在 VS Code 中通过任务运行。"
              "环境依赖：Windows 11、Python 3.13、OpenCV 5.0、numpy 2.3（传统方法在 CPU 上运行）；"
              "深度学习对比另需 PyTorch 2.7 + CUDA（4GB 显存）。")
    cmds = [
        ("基线对比（600 帧快速验证）", "cd classic; python scripts\\eval_improved.py --frames 600"),
        ("全量指标（8,130 帧）", "cd classic; python scripts\\eval_full_mp.py --workers 8 --k 3.0 --topk 50 --alpha 0.6"),
        ("制作 3,000 帧检测视频", "cd classic; python scripts\\make_3000_video.py --frames 3000 --k 3.0 --topk 50 --alpha 0.6 --display-topk 3"),
        ("工作点扫描（K=1/2/3/5/50）", "cd classic; foreach ($k in 1,2,3,5,50) { python scripts\\eval_full_mp.py --workers 8 --topk $k --out \"results\\topk_sweep\\topk$k\" }"),
        ("消融实验", "cd classic; python scripts\\ablation.py --frames 600"),
        ("基线多进程评估（8,130 帧）", "cd classic; python scripts\\eval_baseline_mp.py --workers 8"),
        ("ROC 阈值扫描（600 帧）", "cd classic; python scripts\\make_roc.py --frames 600 --workers 8"),
        ("TRV 复核实验（8,130 帧）", "cd shared; python scripts\\fusion_experiment.py --workers 8 --out results\\fusion"),
        ("深度模型训练（需 GPU）", "cd deep; python train.py --model_names RDIAN --dataset_names IRDST-real --batchSize 16 --nEpochs 40 --optimizer_name Adagrad --lr 0.005"),
        ("深度模型测试（需 GPU）", "cd deep; python test.py --model_names RDIAN --dataset_names IRDST-real --pth_dirs IRDST-real/RDIAN_40.pth.tar"),
        ("演示 GUI（传统 3 方法）", "cd classic; python gui.py"),
        ("演示 GUI（4 方法统一界面，答辩用）", "cd deep; python gui.py"),
    ]
    for name, cmd in cmds:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(name + "：")
        set_run(r, CN_FONT, 10, True)
        p2 = doc.add_paragraph()
        p2.paragraph_format.left_indent = Cm(0.8)
        p2.paragraph_format.space_after = Pt(6)
        r = p2.add_run(cmd)
        set_run(r, CODE_FONT, 9, False, RGBColor(0x33, 0x33, 0x33))

    # ===== 附录 C 核心代码 =====
    heading(doc, "附录 C  核心代码", 1)
    para(doc,
         "以下给出核心算法的 Python 实现（OpenCV/numpy）。完整项目代码见 classic/（src、scripts、gui.py）、"
         "deep/（深度方法：RDIAN 推理、4 方法统一 GUI、训练与测试脚本）与 shared/（TRV 复核等联合实验）。")
    code_files = [
        ("C.1 classic/src/improved.py（改进算法核心）", ROOT / "classic" / "src" / "improved.py"),
        ("C.2 classic/src/algorithms.py（基线方法）", ROOT / "classic" / "src" / "algorithms.py"),
        ("C.3 classic/src/metrics.py（评价指标）", ROOT / "classic" / "src" / "metrics.py"),
        ("C.4 classic/src/video.py（检测结果可视化）", ROOT / "classic" / "src" / "video.py"),
    ]
    for title, path in code_files:
        heading(doc, title, 2)
        if path.exists():
            code = path.read_text(encoding="utf-8")
            code_block(doc, code)

    doc.save(OUT)
    print("saved:", OUT)


THUMB_REL_RE = re.compile(rb'<Relationship[^>]*metadata/thumbnail[^>]*/>')
PATTERNS = [
    r"<dc:creator\b[^>]*>.*?</dc:creator>", r"<dc:creator\s*/>",
    r"<cp:lastModifiedBy\b[^>]*>.*?</cp:lastModifiedBy>", r"<cp:lastModifiedBy\s*/>",
    r"<dc:description\b[^>]*>.*?</dc:description>", r"<dc:description\s*/>",
    r"<cp:revision>.*?</cp:revision>", r"<Company>.*?</Company>", r"<Manager>.*?</Manager>",
]


def strip_thumbnail(path):
    tmp = str(path) + ".strip"
    with zipfile.ZipFile(path, "r") as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename.startswith("docProps/thumbnail."):
                continue
            data = zin.read(item.filename)
            if item.filename == "_rels/.rels":
                data = THUMB_REL_RE.sub(b"", data)
            zout.writestr(item, data)
    os.replace(tmp, path)


def clean_props(path):
    tmp = str(path) + ".clean"
    with zipfile.ZipFile(path, "r") as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename in ("docProps/core.xml", "docProps/app.xml"):
                s = data.decode("utf-8")
                for pat in PATTERNS:
                    s = re.sub(pat, "", s, flags=re.S)
                data = s.encode("utf-8")
            zout.writestr(item, data)
    os.replace(tmp, path)


if __name__ == "__main__":
    build()
    strip_thumbnail(OUT)
    clean_props(OUT)
    print("post-processed:", OUT)
