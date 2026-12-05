# -*- coding: utf-8 -*-
"""生成《课程设计项目使用说明》Word 文档（第 2 题：红外弱小目标检测）。"""
from __future__ import annotations

import os
import re
import zipfile

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor, Cm

OUT = r"D:\course-design\ir_small_target\docs\课程设计项目使用说明.docx"

CN_FONT = "微软雅黑"
CODE_FONT = "Consolas"


def set_run_font(run, name=CN_FONT, size=None, bold=None, color=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color


def add_para(doc, text, size=10.5, bold=False, color=None, space_after=4):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    run = p.add_run(text)
    set_run_font(run, CN_FONT, size, bold, color)
    return p


def add_code(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.left_indent = Cm(0.5)
    run = p.add_run(text)
    set_run_font(run, CODE_FONT, 9, False, RGBColor(0x33, 0x33, 0x33))
    # 浅灰底纹
    shading = p._p.get_or_add_pPr().makeelement(qn("w:shd"), {})
    shading.set(qn("w:val"), "clear")
    shading.set(qn("w:color"), "auto")
    shading.set(qn("w:fill"), "F2F2F2")
    p._p.get_or_add_pPr().append(shading)
    return p


def add_table(doc, headers, rows, widths=None, font_size=9):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        r = hdr[i].paragraphs[0].add_run(h)
        set_run_font(r, CN_FONT, font_size, bold=True)
        hdr[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(val))
            set_run_font(r, CN_FONT, font_size)
    if widths:
        for row in table.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def build():
    doc = Document()

    # 默认样式
    style = doc.styles["Normal"]
    style.font.name = CN_FONT
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), CN_FONT)

    # 页边距
    for section in doc.sections:
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.2)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)

    # ===== 封面 =====
    for _ in range(5):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("课程设计（第 2 题·红外弱小目标检测）")
    set_run_font(r, CN_FONT, 22, True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("项目使用说明")
    set_run_font(r, CN_FONT, 26, True, RGBColor(0x1F, 0x4E, 0x79))
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("——VS Code 里都有什么、哪些要运行、结果在哪里")
    set_run_font(r, CN_FONT, 13, False, RGBColor(0x59, 0x59, 0x59))
    for _ in range(8):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("项目目录：D:\\course-design\\ir_small_target")
    set_run_font(r, CN_FONT, 11)
    doc.add_page_break()

    # ===== 一、结论 =====
    doc.add_heading("一、先回答：作业做完了吗？", level=1)
    add_para(
        doc,
        "做完了。题目要求的四件事——算法模型与改进、IRDST 数据集定量评价、"
        "不少于 3000 帧检测视频、改进策略与消融——都已经在项目里完成并跑出了结果。",
        size=11,
        bold=True,
    )
    add_para(doc, "对照题目要求，完成情况如下：")
    add_table(
        doc,
        ["题目要求", "完成情况", "对应文件"],
        [
            ["针对弱目标（<9×9）设计算法模型", "完成：Top-hat / MPCM 两条基线 + 改进算法 V2", "classic\\src\\algorithms.py、classic\\src\\improved.py"],
            ["提出改进策略", "完成：MPCM+Top-hat 融合 + 局部归一化 + 自适应候选筛选，并有消融实验", "classic\\src\\improved.py、classic\\results\\ablation\\"],
            ["在 IRDST 数据集上测试", "完成：test 8,130 帧 + train 32,523 帧全量", "classic\\results\\improved_full\\"],
            ["给出定量评价结果", "完成：像素级 Pd/Fa/F1 + 目标级 Pd，含与基线对比", "classic\\results\\ 下各 metrics.csv"],
            ["不少于 3000 张图片检测结果（视频）", "完成：3,000 帧检测视频，10 fps", "classic\\results\\improved_full\\detection_3000.mp4"],
            ["完整代码", "完成：src 4 个模块 + scripts 14 个脚本 + deep 深度分支", "classic\\src\\、classic\\scripts\\、deep\\"],
            ["（拓展）深度学习对比", "完成：RDIAN 训练与评估 + TRV 免训练复核（目标级 F1 0.863）", "deep\\、shared\\results\\fusion\\"],
            ["报告/PPT 材料（课程要求）", "提供了完整报告、答辩 PPT、讲稿手册与三份大纲", "docs\\"],
        ],
        widths=[3.5, 7.0, 4.5],
    )
    add_para(doc, "核心结果（IRDST 测试集全量 8,130 帧）：", bold=True)
    add_table(
        doc,
        ["方法", "像素级 Pd", "Fa（×10⁻³）", "像素级 F1", "目标级 Pd", "目标级 F1"],
        [
            ["Top-hat（基线）", "0.369", "1.82", "0.017", "0.504", "0.015"],
            ["MPCM（基线）", "0.754", "1.92", "0.021", "0.940", "0.010"],
            ["改进 V2（最终配置）", "0.904", "0.145", "0.399", "0.958", "0.515"],
        ],
        widths=[4.0, 2.8, 3.0, 2.6, 2.6],
    )
    add_para(
        doc,
        "一句话解释：最终配置为“多尺度 MPCM（含 scale=1）+ Top-hat 融合 + 局部归一化 + 阈值 k=3.0 + 自适应筛选（alpha=0.6）”，"
        "全量测试集目标级检出率 95.8%、误报率（Fa）0.145×10⁻³、F1 0.399；"
        "相对 MPCM 虚警降低约 13.3 倍，且无需手动调参。",
    )

    # ===== 二、项目地图 =====
    doc.add_heading("二、VS Code 里都有什么（项目地图）", level=1)
    add_para(
        doc,
        "VS Code 左侧的文件树就是项目目录。下表中“作用”一列用大白话说明每个东西是干什么的，"
        "“你需要看吗”一列帮你决定哪些可以忽略。",
    )
    add_table(
        doc,
        ["文件夹 / 文件", "作用", "你需要看吗"],
        [
            ["README.md", "项目总说明：环境、数据、命令、最终结果表", "要看，第一份文件"],
            ["classic\\src\\", "核心算法代码（5 个模块）", "写报告/答辩时看代码用"],
            ["classic\\src\\algorithms.py", "基线方法：Top-hat、MPCM、阈值分割", "了解基线即可"],
            ["classic\\src\\improved.py", "★ 改进算法 V2 的核心代码（答辩重点）", "重点看"],
            ["classic\\src\\metrics.py", "评价指标：Pd、Fa、F1、目标级匹配", "了解"],
            ["classic\\src\\video.py", "检测结果画框、拼视频的工具函数", "不用细看"],
            ["gui.py", "传统方法演示 GUI（改进 V2 / MPCM / Top-hat）", "可选，答辩用统一界面"],
            ["classic\\scripts\\", "实验脚本：跑数据、评估、消融、生成视频（14 个，另有 _archive 归档）", "知道名字即可"],
            ["data\\", "数据集（IRDST_real 等 4 个数据集）", "不用打开，很大"],
            ["classic\\results\\", "★ 所有实验结果：视频、指标表、对比图", "重点看"],
            ["deep\\", "★ 深度对比分支：RDIAN 推理、4 方法统一 GUI、训练/测试脚本", "答辩演示用 deep\\gui.py"],
            ["deep\\gui.py", "★ 答辩用的统一 GUI：RDIAN + 3 种传统方法同窗切换", "重点看"],
            ["docs\\", "★ 报告、PPT、答辩讲稿、使用说明与三份大纲", "重点看"],
            [".vscode\\tasks.json", "VS Code 一键运行的任务配置（16 个任务）", "运行实验用"],
            ["demo_synthetic.py", "不依赖数据集的自检脚本（验证环境）", "可选"],
            ["requirements.txt", "依赖说明（本机已装好）", "不用管"],
        ],
        widths=[4.2, 8.3, 2.5],
    )

    # ===== 三、先看什么 =====
    doc.add_heading("三、打开项目后，先看这 4 样", level=1)
    add_para(
        doc,
        "1. classic\\results\\improved_full\\detection_3000.mp4 —— 这是题目要求的 3000 帧检测视频，"
        "双击用播放器打开。红色方框是算法检测结果，绿色圆环+十字是人工标注（真值），左上角显示帧号和该帧检测数。",
    )
    add_para(
        doc,
        "2. classic\\results\\improved_full\\summary.csv —— 改进算法在测试集全量 8,130 帧上的汇总指标"
        "（用记事本或 Excel 打开）。",
    )
    add_para(
        doc,
        "3. classic\\results\\IRDST_real_test\\metrics.csv —— 基线（Top-hat、MPCM）在测试集上的指标，"
        "用来和上面一行对比，写报告时直接引用。",
    )
    add_para(
        doc,
        "4. docs\\报告大纲.md、docs\\PPT大纲.md、docs\\文献调研.md —— 写报告、做 PPT 用的现成材料。",
    )
    add_para(
        doc,
        "5. docs\\课程设计报告_红外弱小目标检测.docx、docs\\课程设计答辩_红外弱小目标检测.pptx、"
        "docs\\答辩讲稿与现场演示手册.docx —— 已完成的报告、PPT 和逐页讲稿，可直接用于答辩。",
    )

    # ===== 四、怎么运行 =====
    doc.add_heading("四、需要运行哪些？怎么运行？", level=1)
    doc.add_heading("4.1 结论：分三种情况", level=2)
    add_para(
        doc,
        "情况 A：你只是要交作业、给老师看结果 —— 什么都不用运行。视频、指标、文档已经在 results 和 docs 里，直接打开即可。",
        bold=True,
    )
    add_para(
        doc,
        "情况 B：答辩时要现场演示算法在跑 —— 运行【任务 6：改进算法 600 帧对比】，约 1~2 分钟，"
        "会在终端打印对比表格（基线 vs 改进），并生成一段对比视频。",
        bold=True,
    )
    add_para(
        doc,
        "情况 C：要重新生成 3000 帧视频 / 重新跑全量指标（比如换了参数）—— 运行【任务 11】生成视频（约 6 分钟），"
        "运行【任务 9】重新算全量指标（约 4 分钟）。",
        bold=True,
    )

    doc.add_heading("4.2 在 VS Code 里运行的步骤", level=2)
    add_para(doc, "第 1 步：打开 VS Code，左侧文件树能看到 ir_small_target 项目（如果没打开，用“文件 → 打开文件夹”选 D:\\course-design\\ir_small_target）。")
    add_para(doc, "第 2 步：按 Ctrl + Shift + B（或菜单“终端 → 运行任务”），屏幕上方会弹出任务列表。")
    add_para(doc, "第 3 步：用方向键或鼠标选择要跑的任务，回车。VS Code 底部会弹出“终端”，命令和输出都显示在那里，你能看到它一步步在跑。")
    add_para(doc, "第 4 步：等它跑完。终端最后一行出现“退出码: 0”或“EXIT CODE: 0”就是成功；出现红色报错才需要处理。")

    doc.add_heading("4.3 16 个任务分别是什么", level=2)
    add_table(
        doc,
        ["任务名", "作用", "耗时", "输出"],
        [
            ["1. 合成数据自检（demo）", "不依赖数据集，验证算法流程能跑通", "约 10 秒", "classic\\results\\demo_*.mp4 和一张示例图"],
            ["2. 跑 IRSTD-1K 测试集基线", "补充数据集：IRSTD-1K 基线指标", "约 1 分钟", "classic\\results\\IRSTD-1K_test\\"],
            ["3. 跑 NUAA-SIRST 测试集基线", "补充数据集：NUAA-SIRST 基线指标", "约 1 分钟", "classic\\results\\NUAA-SIRST_test\\"],
            ["4. 跑 NUDT-SIRST 测试集基线", "补充数据集：NUDT-SIRST 基线指标", "约 2 分钟", "classic\\results\\NUDT-SIRST_test\\"],
            ["5. 跑 IRDST 基线（test 全量）", "Top-hat / MPCM 在 IRDST 测试集全量的指标", "约 15 分钟", "classic\\results\\IRDST_real_test\\"],
            ["6. 改进算法 600 帧对比", "★ 演示用：基线 vs 改进在同一批图上的对比", "约 1~2 分钟", "classic\\results\\compare\\"],
            ["7. 改进算法参数扫描", "实验脚本：扫 k / alpha 等参数（已归档）", "约 5 分钟", "终端打印表格"],
            ["8. 检查数据集目录结构", "检查 IRDST 数据放得对不对", "几秒", "终端打印"],
            ["9. 改进算法全量指标（多进程）", "★ 重新计算改进算法在 test 全量的指标", "约 4 分钟", "classic\\results\\improved_full\\summary.csv"],
            ["10. 消融实验（600 帧）", "★ 证明每个改进点都有用（报告“充分性”评分）", "约 3 分钟", "classic\\results\\ablation\\ablation_metrics.csv"],
            ["11. 生成 3000 帧检测视频", "★ 重新生成题目要求的视频", "约 6 分钟", "classic\\results\\improved_full\\detection_3000.mp4"],
            ["12. 打开演示 GUI（传统）", "传统 3 种方法的图形界面", "几秒", "弹出演示窗口"],
            ["13. 课程知识点演示图", "生成 6 张课程知识点图（灰度/频域/形态学/边缘/分割/特征）", "约 10 秒", "classic\\results\\course_points\\"],
            ["14. ROC 阈值扫描（600 帧）", "复现报告 4.6 节的 Pd-Fa 曲线", "约 10 分钟", "classic\\results\\roc\\"],
            ["15. 基线多进程评估（全量）", "重算 Top-hat / MPCM 全量指标（含目标级 F1）", "约 5 分钟", "classic\\results\\IRDST_real_test\\"],
            ["16. 统一 GUI（4 方法，答辩用）", "★ 答辩演示：RDIAN + 改进 V2 / MPCM / Top-hat 同窗切换，内置视频播放", "先加载 5~10 秒", "弹出统一界面"],
        ],
        widths=[4.0, 6.5, 2.0, 3.0],
        font_size=8.5,
    )
    add_para(doc, "备注：任务 7（参数扫描）为实验脚本，以归档路径（classic\\scripts\\_archive）保存；"
                  "日常复现用任务 9（指标）和任务 11（视频），答辩演示用任务 16（统一 GUI）。")

    doc.add_heading("4.4 不想用任务界面？也可以手动敲命令", level=2)
    add_para(doc, "在 VS Code 底部终端（Ctrl + `）里直接粘贴命令，效果一样：")
    add_code(doc, "cd classic; & 'D:\\sdxx\\anaconda3\\python.exe' scripts\\eval_improved.py --frames 600")
    add_para(doc, "这条是“基线 vs 改进算法 600 帧对比”。其他命令见附录一。")

    doc.add_heading("4.5 演示 GUI（答辩推荐）", level=2)
    add_para(
        doc,
        "项目里有两个 GUI，答辩统一用任务 16（deep\\gui.py，4 种方法同窗切换）：",
    )
    add_table(
        doc,
        ["GUI", "启动方式", "能做什么"],
        [
            ["统一界面（推荐）", "任务 16，或 cd deep 后 python gui.py",
             "RDIAN / 改进 V2 / MPCM / Top-hat 四种方法同窗切换；内置视频播放；可调传统 K"],
            ["传统界面", "任务 12，或 cd classic 后 python gui.py",
             "只有传统 3 种方法；带知识点演示图按钮"],
        ],
        widths=[3.6, 5.6, 8.0],
    )
    add_para(doc, "统一界面（deep\\gui.py）的界面元素：")
    add_table(
        doc,
        ["界面元素", "作用"],
        [
            ["左画布", "原始红外图像"],
            ["右画布", "检测结果：红色方框=算法检测，绿色圆环=人工标注的真值"],
            ["模型下拉框", "RDIAN（深度）/ 改进 V2 / MPCM / Top-hat（同窗切换）"],
            ["检测按钮", "对当前帧检测，状态栏显示检测数、耗时、目标级 PD、像素级 FA、mIoU"],
            ["传统 K", "改进 V2 每帧保留的候选数（1~50），现场演示召回–精度工作点"],
            ["选择权重 / 重新加载", "RDIAN 默认自动匹配 log\\IRDST-real\\RDIAN_40.pth.tar，也可手动指定"],
            ["上一帧 / 下一帧 / 播放", "序列逐帧浏览或自动播放"],
            ["▶ 播放视频 / ↩ 返回图像", "窗口内直接播放 3000 帧检测视频，看完一键回到检测界面"],
        ],
        widths=[4.5, 10.5],
    )
    add_para(
        doc,
        "答辩现场演示流程（与《答辩讲稿与现场演示手册》一致）：打开统一界面（默认 RDIAN）→ 点“检测” → "
        "切“改进 V2（传统）”检测 → 切“MPCM / Top-hat”对比红框数量 → 传统 K 改 1 演示工作点 → "
        "点“播放”看连续帧 → 点“播放视频”看 3000 帧视频 → “↩ 返回图像”收尾。",
    )

    # ===== 五、结果地图 =====
    doc.add_heading("五、结果都在哪里（结果地图）", level=1)
    add_table(
        doc,
        ["文件", "内容", "什么时候用"],
        [
            ["classic\\results\\improved_full\\detection_3000.mp4", "★ 3000 帧检测视频（红框=检测，绿框=真值）", "交作业、答辩演示"],
            ["classic\\results\\improved_full\\summary.csv", "改进算法 test 全量 8,130 帧汇总：Pd 0.904 / Fa 0.145 / F1 0.399 / 目标级 0.958", "写报告数字引用"],
            ["classic\\results\\improved_full\\per_frame_metrics.csv", "test 每帧的指标明细", "画曲线、找失败样例"],
                        ["classic\\results\\ablation\\ablation_metrics.csv", "★ 消融实验：A/B/C/D 四个变体的指标", "答辩被问“改进点有没有用”时用"],
            ["classic\\results\\IRDST_real_test\\metrics.csv", "基线 Top-hat / MPCM 的 test 全量指标", "和改进行对比"],
            ["classic\\results\\IRDST_real_test\\det_tophat.mp4、det_mpcm.mp4", "基线的检测视频（前 400 帧，红框检测、绿框真值）", "对比展示"],
            ["classic\\results\\IRSTD-1K_test\\ 等 3 个补充数据集目录", "补充数据集的基线与检测视频", "报告“泛化性”小节"],
            ["classic\\results\\compare\\compare_metrics.csv", "600 帧上基线 vs 改进的对比表", "答辩现场跑任务 6 的结果"],
            ["shared\\results\\basicirstd_rdian\\detection_3000.mp4", "★ RDIAN 深度模型的 3000 帧检测视频", "深度对比、统一界面默认视频"],
            ["shared\\results\\fusion\\summary.csv", "★ TRV 免训练复核实验：RDIAN 与 +TRV 的目标级指标", "讲“深度支线的原创改进”时用"],
            ["shared\\results\\report_figures_deep\\", "训练曲线、方法对比、工作点曲线、融合效果图", "PPT / 报告插图"],
        ],
        widths=[5.5, 7.0, 2.8],
        font_size=8.5,
    )

    # ===== 六、指标怎么读 =====
    doc.add_heading("六、指标怎么读（写报告要用）", level=1)
    add_table(
        doc,
        ["指标", "含义", "怎么看"],
        [
            ["像素级 Pd（检测率）", "被检出的目标像素占全部目标像素的比例", "越高越好"],
            ["Fa（虚警率，×10⁻³）", "每 100 万像素里误报的像素数（表中数值按千分之一计）", "越低越好"],
            ["F1", "检测率与准确率的综合分数", "越高越好"],
            ["目标级 Pd", "把目标当成一个整体，检出的目标数占比（中心距离 ≤4 像素算命中）", "越高越好，最直观"],
        ],
        widths=[4.0, 8.5, 3.0],
    )
    add_para(
        doc,
        "报告里最有说服力的一句：在 IRDST 测试集 8,130 帧上，改进方法目标级检出率 95.8%（MPCM 为 94.0%），"
        "同时误报率降到基线的约 1/13。这两句话都有 CSV 文件支撑，可以直接引用。",
    )

    # ===== 七、报告/PPT =====
    doc.add_heading("七、写报告、做 PPT 用什么材料", level=1)
    add_para(doc, "docs 文件夹里的成品与大纲都可以直接用：")
    add_table(
        doc,
        ["文件", "内容", "怎么用"],
        [
            ["docs\\课程设计报告_红外弱小目标检测.docx", "★ 完整课程设计报告（含深度对比与 TRV 章节）", "交作业、直接改名字与分工"],
            ["docs\\课程设计答辩_红外弱小目标检测.pptx", "★ 25 页图文答辩 PPT", "答辩放映"],
            ["docs\\答辩讲稿与现场演示手册.docx", "★ 逐页讲稿、演示脚本、应急预案、问答预案", "答辩前照着念/预演"],
            ["docs\\报告大纲.md", "报告的结构、结果表、消融表、分工模板", "改报告时对照"],
            ["docs\\PPT大纲.md", "7 分钟汇报的 12 页安排、每页讲什么、答辩问题预案", "改 PPT 时对照"],
            ["docs\\文献调研.md", "传统与深度方法、数据集、评价指标、参考文献", "报告“相关工作”直接引用"],
        ],
        widths=[5.2, 7.4, 3.4],
    )
    add_para(doc, "提醒：报告与 PPT 里的“小组分工”要按你们实际 6 个人核对；排版按学校要求微调即可。")

    # ===== 八、课程知识点 =====
    doc.add_heading("八、老师要求至少三个课程知识点，怎么对应？", level=1)
    add_para(
        doc,
        "本设计实际用到了 6 个课程知识点（对应课件：灰度空间/图像增强、频域空间、形态学滤波、"
        "边缘检测、图像分割、图像特征描述），超过“至少三个”的要求，且每一点都有演示图：",
    )
    add_table(
        doc,
        ["课程知识点", "在项目中的体现", "演示图"],
        [
            ["灰度空间 / 图像增强", "红外灰度图处理、直方图均衡", "classic\\results\\course_points\\01_gray.png"],
            ["频域空间", "傅里叶频谱 + 频域高通滤波验证小目标高频特性", "classic\\results\\course_points\\02_frequency.png"],
            ["形态学滤波", "Top-hat（开运算估计背景），改进算法核心组件", "classic\\results\\course_points\\03_morphology.png"],
            ["边缘检测", "Sobel / Laplacian 对比，说明弱小目标无边缘、不适用", "classic\\results\\course_points\\04_edge.png"],
            ["图像分割", "Otsu / 自适应阈值 + 连通域分析", "classic\\results\\course_points\\05_segmentation.png"],
            ["图像特征描述", "候选目标面积/峰值/对比度特征与自适应筛选", "classic\\results\\course_points\\06_features.png"],
        ],
        widths=[4.0, 8.5, 3.0],
    )
    add_para(doc, "答辩话术（建议）：先说明“本设计用到了 6 个课程知识点”，再展开其中 3 个：", bold=True)
    add_para(doc, "① 形态学滤波：Top-hat 用开运算估计背景，原图减背景突出小目标，这是检测的核心；")
    add_para(doc, "② 频域空间：傅里叶幅度谱显示小目标对应高频成分，频域高通滤波也能检测到目标；")
    add_para(doc, "③ 图像分割：自适应阈值把响应图二值化，再用连通域分析定位目标。")
    add_para(doc, "其余三点（灰度增强、边缘检测、特征描述）作为补充说明，展示知识面。")

    # ===== 九、常见问题 =====
    doc.add_heading("九、常见问题（照着看）", level=1)
    qas = [
        ("Q1：需要装 PyTorch / 深度学习环境吗？",
         "传统部分不需要，只用到 OpenCV 和 numpy（已装好）；深度对比分支需要 PyTorch，"
         "清单见 requirements.txt，本机已装 torch 2.7.1+cu126。"),
        ("Q2：视频为什么是 3000 帧？为什么要这么久？",
         "题目要求“不少于 3000 张图片检测结果”。脚本要对 3000 张图逐帧做检测、画框、编码成视频，"
         "每帧约 0.1 秒，所以 6 分钟左右。"),
        ("Q3：点了任务没反应 / 终端一闪而过？",
         "看终端最后一行：出现“退出码: 0”说明成功，结果文件已生成；如果出现红色 Traceback，把报错内容发我。"),
        ("Q4：重跑任务会不会把已有结果覆盖掉？",
         "会覆盖同名文件（比如再跑任务 11 会重新生成 detection_3000.mp4），但参数和输入没变的话结果一样，不用担心。"),
        ("Q5：为什么以传统方法为主线？深度学习做了什么？",
         "显卡是 RTX 3050 4GB，跑不了大规模网络；传统方法不需要训练数据、CPU 可跑、可解释性强，"
         "而且通过消融实验证明了改进有效。为界定能力边界，我们另用 deep/ 分支训练了 RDIAN 作对照"
         "（目标级 F1 0.842），并提出免训练的 TRV 复核把 F1 提到 0.863，见 deep/ 与报告 4.11、4.12 节。"),
        ("Q6：数据在哪里？我能删吗？",
         "数据在 data\\ 文件夹（IRDST_real 等，约 5GB）。删了就不能重跑实验，但已经生成的结果不受影响。"
         "如果磁盘紧张，删了以后要重跑得重新下载。"),
        ("Q7：参数 k、win、topk 是什么？",
         "k 是检测阈值（越大越严格、虚警越少但可能漏检）；win 是局部归一化的窗口大小；"
         "topk 是每帧最多保留的候选目标数。默认 k=3.0、win=31、topk=50、alpha=0.6（自适应筛选），是参数扫描选出来的。"),
        ("Q8：为什么算法用“自动阈值”和“自适应筛选”？",
         "自动阈值 = 每帧取响应最强的前 0.2% 像素作为候选，按图像自适应、无需手动调阈值；"
         "自适应筛选 = 保留峰值 ≥60% 最高峰值的候选，目标多时自动多留、目标少时自动少留，"
         "也不依赖固定数量。两者都不需要人工调参，最终配置在 8,130 帧测试集上目标级 Pd 0.958。"),
        ("Q9：老师问“你的创新点是什么”怎么答？",
         "① 多尺度 MPCM 与 Top-hat 响应融合，兼顾小目标增强和边缘抑制；② 局部归一化（CFAR 思路）压背景杂波；"
         "③ 自适应候选筛选把虚警压到基线的约 1/13。每一条都有消融数据支撑（见 classic\\results\\ablation\\）。"),
    ]
    for q, a in qas:
        add_para(doc, q, bold=True)
        add_para(doc, a)

    # ===== 十、检查清单 =====
    doc.add_heading("十、答辩前检查清单", level=1)
    checklist = [
        "视频 classic\\results\\improved_full\\detection_3000.mp4 能正常播放（3000 帧、10 秒一帧不卡）",
        "能打开 classic\\results\\improved_full\\summary.csv 并说清 Pd/Fa/F1/目标级 Pd 的含义",
        "能打开 classic\\results\\ablation\\ablation_metrics.csv 并讲清 A→D 每一步的作用",
        "能讲清改进算法的四个步骤（MPCM → Top-hat 融合 → 局部归一化 → 自适应筛选）",
        "能现场跑任务 6 演示（约 2 分钟，提前试一次确保不报错）",
        "能打开统一 GUI（任务 16）并演示四方法切换、传统 K 工作点、视频播放",
        "能演示 RDIAN 与 Top-hat 的虚警对比（16 个框 vs 103 个框）",
        "能打开课程知识点演示图（任务 13）并对应说出至少 3 个知识点",
        "报告里的分工表已填好，数字引用与 CSV 一致",
        "PPT 按 docs\\PPT大纲.md 的 12 页结构做好，带上答辩问题预案",
    ]
    for item in checklist:
        p = doc.add_paragraph(style="List Bullet")
        r = p.add_run(item)
        set_run_font(r, CN_FONT, 10.5)

    # ===== 附录 =====
    doc.add_heading("附录一：命令速查表", level=1)
    add_para(doc, "以下命令在项目根目录 D:\\course-design\\ir_small_target 的终端里执行（VS Code 默认就在这个目录）；cd classic / cd deep 用于切换工作目录。")
    cmds = [
        ("演示：基线 vs 改进 600 帧对比", "cd classic; & 'D:\\sdxx\\anaconda3\\python.exe' classic\\scripts\\eval_improved.py --frames 600"),
        ("重新算全量指标（test 8,130 帧）", "cd classic; & 'D:\\sdxx\\anaconda3\\python.exe' classic\\scripts\\eval_full_mp.py --workers 8"),
        ("重新生成 3000 帧视频", "cd classic; & 'D:\\sdxx\\anaconda3\\python.exe' classic\\scripts\\make_3000_video.py --frames 3000"),
        ("消融实验", "cd classic; & 'D:\\sdxx\\anaconda3\\python.exe' classic\\scripts\\ablation.py --frames 600"),
        ("参数扫描（已归档）", "cd classic; & 'D:\\sdxx\\anaconda3\\python.exe' classic\\scripts\\_archive\\tune_v2.py --frames 100"),
        ("打开传统 GUI（3 方法）", "cd classic; & 'D:\\sdxx\\anaconda3\\python.exe' gui.py"),
        ("打开统一 GUI（4 方法，答辩用）", "cd deep; & 'D:\\sdxx\\anaconda3\\python.exe' gui.py"),
        ("深度模型测试（需 GPU）", "cd deep; & 'D:\\sdxx\\anaconda3\\python.exe' test.py --model_names RDIAN --dataset_names IRDST-real --pth_dirs IRDST-real/RDIAN_40.pth.tar"),
        ("生成课程知识点演示图", "cd classic; & 'D:\\sdxx\\anaconda3\\python.exe' classic\\scripts\\course_points_demo.py"),
        ("合成数据自检", "cd classic; & 'D:\\sdxx\\anaconda3\\python.exe' demo_synthetic.py"),
    ]
    for title, cmd in cmds:
        add_para(doc, title, bold=True, space_after=2)
        add_code(doc, cmd)

    doc.save(OUT)
    print("saved:", OUT)


# 按课程约定清理缩略图与作者信息
THUMB_REL_RE = re.compile(rb'<Relationship[^>]*metadata/thumbnail[^>]*/>')
PATTERNS = [
    r"<dc:creator\b[^>]*>.*?</dc:creator>",
    r"<dc:creator\s*/>",
    r"<cp:lastModifiedBy\b[^>]*>.*?</cp:lastModifiedBy>",
    r"<cp:lastModifiedBy\s*/>",
    r"<dc:description\b[^>]*>.*?</dc:description>",
    r"<dc:description\s*/>",
    r"<cp:revision>.*?</cp:revision>",
    r"<Company>.*?</Company>",
    r"<Manager>.*?</Manager>",
]


def strip_thumbnail(path):
    tmp = path + ".strip"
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
    tmp = path + ".clean"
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
