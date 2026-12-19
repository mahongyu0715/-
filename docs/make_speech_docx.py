# -*- coding: utf-8 -*-
"""生成《答辩讲稿与现场演示手册》（Word）。

内容：
1. 使用说明与时间分配
2. 逐页讲稿（含自动读取的 PPT 备注栏）
3. 现场演示手册（准备清单、演示脚本、应急预案）
4. 答辩问答预案
5. 附录：命令速查

用法：
    python docs/make_speech_docx.py
"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from pptx import Presentation

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'docs' / '答辩讲稿与现场演示手册.docx'

CN_FONT = '宋体'
HEAD_FONT = '黑体'
GRAY = RGBColor(0x59, 0x59, 0x59)
DARK = RGBColor(0x1F, 0x4E, 0x79)
RED = RGBColor(0xC0, 0x39, 0x2B)


# ---------------- 排版助手 ----------------
def set_run(run, name=CN_FONT, size=10.5, bold=None, color=None, italic=None):
    run.font.name = 'Times New Roman'
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn('w:ascii'), 'Times New Roman')
    rfonts.set(qn('w:hAnsi'), 'Times New Roman')
    rfonts.set(qn('w:eastAsia'), name)
    run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color
    if italic is not None:
        run.font.italic = italic


def para(doc, text, size=11, bold=False, indent=True, color=None, italic=False,
         align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=4):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.4
    if indent:
        p.paragraph_format.first_line_indent = Pt(22)
    p.alignment = align
    r = p.add_run(text)
    set_run(r, CN_FONT, size, bold, color, italic)
    return p


def heading(doc, text, level):
    h = doc.add_heading(level=level)
    r = h.add_run(text)
    size = {0: 20, 1: 15, 2: 13, 3: 11.5}[level]
    set_run(r, HEAD_FONT, size, True, DARK if level <= 1 else RGBColor(0x1F, 0x1F, 0x1F))
    return h


def table(doc, headers, rows, widths=None, font_size=9.5, caption=None):
    if caption:
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(2)
        r = cap.add_run(caption)
        set_run(r, CN_FONT, 9, True)
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = ''
        rr = c.paragraphs[0].add_run(h)
        set_run(rr, CN_FONT, font_size, True)
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ''
            rr = cells[i].paragraphs[0].add_run(str(v))
            set_run(rr, CN_FONT, font_size)
            cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


# ---------------- 讲稿内容 ----------------
# (页码, 建议秒数, 标记, 口播稿, 过渡/提示)
# ★ 主讲  ○ 快速带过  △ 时间不足可跳过
SPEECH = {
    1: (10, '★', '各位老师好，我们是第 6 组，汇报题目是《红外弱小目标检测——基于多尺度对比度与形态学融合的改进算法》。下面由我代表小组汇报。'),
    2: (5, '○', '汇报分三个部分：方法与改进、实验结果、以及我们补充的深度学习对比。'),
    3: (25, '★', '红外成像不受光照影响，广泛用于夜间监控与预警。难点在于目标极小——右边是真实数据，绿色小圈就是目标，实测平均面积只有 9.9 个像素，没有纹理和形状特征。再叠加低信噪比、云层与建筑边缘的强干扰，极易漏检并产生大量虚警。'),
    4: (18, '★', '题目要求针对小于 9×9 的目标设计算法、提出改进，在 IRDST 上定量评价，并给出 3000 帧检测视频。这张表逐条对应我们的完成情况：算法、改进、测试、指标、视频全部完成，另外补做了深度学习对比作为加分项。'),
    5: (25, '★', '数据用的是 IRDST 真实子集，训练 32,523 帧、测试 8,130 帧。左图统计了测试集全部 8,341 个目标的尺寸：97.1% 小于 9×9，平均面积 9.9 像素，完全符合题目对"弱小目标"的定义。'),
    6: (15, '★', '评价采用两套口径：像素级看 Pd、Fa、F1，目标级看检出率与 F1。目标只有几个像素，像素级指标会被大面积背景稀释，所以两者必须同时报告。'),
    7: (12, '○', '相关工作方面，传统方法可解释、无需训练但虚警高；深度方法精度高但依赖标注与算力。所以我们以传统方法为主线做改进，同时用深度方法做对照。'),
    8: (18, '★', 'Top-hat 用开运算估计背景再相减。看右下角这张图：亮度较高的地面被整体保留，虚警成片出现——这是它的致命问题。'),
    9: (18, '★', 'MPCM 用中心 patch 与周围 8 个邻居比较亮度，对弱小目标更敏感；但云边缘同样满足"局部更亮"，虚警反而更高。它也是我们改进的基础。'),
    10: (28, '★', '我们的改进按三段式组织：先增强响应，再归一化定阈值，最后筛选控制数量，共 6 项改进。每一项都有明确的动机，后面两页展开。'),
    11: (22, '★', 'P1 把最小尺度 1 加入 MPCM，覆盖 1~2 像素的极弱目标；P2 把 Top-hat 与 MPCM 逐像素取最大，只保留"至少一路强"的候选。消融显示这一步让虚警降低约 8 倍。'),
    12: (22, '★', '后四项体现"解耦"思想：阈值只负责不漏检，筛选负责不误报。局部归一化抑制大尺度杂波，自适应阈值 μ+3σ 适应不同场景，最后按峰值相对强度筛选候选。'),
    13: (8, '○', '全部实验在同一台 4GB 显存的笔记本上完成，传统方法纯 CPU 单帧 60~100 毫秒。'),
    14: (28, '★', '核心结果：目标级检出率 95.8%，虚警率 0.145×10⁻³。相比 MPCM 基线，检出率高 1.8 个百分点、虚警降低 13.3 倍、像素级 F1 提升约 19 倍。'),
    15: (22, '★', '消融实验逐项验证：Top-hat 融合让虚警降低约 8 倍，自适应筛选再降一半并把 F1 从 0.145 提到 0.397，代价是检出率从 0.981 略降到 0.954。'),
    16: (14, '★', '六个典型场景——云层、山地、建筑、低对比度、多干扰、亮背景，都能正确定位目标。'),
    17: (18, '★', '我们也主动分析了失败：漏检发生在对比度极低的目标，虚警集中在云边缘与亮背景。这是单帧方法在"虚警—漏检"之间的固有取舍。'),
    18: (22, '★', '按题目要求制作了 3000 帧检测视频，红框是算法检测、绿圈是人工真值。我们还做了可交互的演示界面，稍后可以现场演示。'),
    19: (18, '★', '为对比传统方法与深度方法，我们用 IRDST 原论文的 RDIAN 做对照。网络结构没有修改，工作集中在 4GB 适配：bf16 混合精度、显存峰值 3.5GB、锁频控温，40 轮训练约 6.6 小时。'),
    20: (22, '★', '统一口径下 RDIAN 的目标级 F1 0.842、虚警低 8.5 倍，确实更好。但代价是 4 万帧标注与 6.6 小时 GPU 训练——这就是我们选择传统方法主线的实证依据。'),
    21: (28, '★', '但我们并不是只调用了开源模型。我们提出 TRV 免训练复核：用自研方法的归一化响应给深度检出打分，不重训网络就能把目标级 F1 再提高 2.1 个百分点；τ=6 时虚警降低 27%。同时我们验证了并集融合是错误方向。'),
    22: (22, '★', '有人会问目标级 F1 0.515 是不是太低。这其实是高召回工作点的结果：限制每帧候选数后，K=1 时 F1 达 0.829，逼近深度模型；K=50 时召回 0.958。所以我们提供的是一族工作点。'),
    23: (10, '△', '训练曲线显示第 15 轮后指标基本饱和，继续训练反而牺牲精确率，说明 40 轮足够。'),
    24: (18, '★', '总结一下：改进算法零训练、CPU 实时，目标级检出 95.8%；深度方法上限更高但成本高；我们提出的 TRV 让两条路线可以互补。'),
    25: (8, '★', '这是小组分工。汇报完毕，请各位老师批评指正。'),
}

DEMO_ROWS = [
    ['演示 1', '深度模型（默认）',
     '1) 启动 deep 目录的 gui.py（默认 RDIAN，自动加载 epoch 40）\n2) 点"检测"\n3) 指向状态栏：0.217M、cuda、54ms、目标级 PD',
     '同一帧只框出 1~2 个目标，几乎无虚警',
     '25 秒'],
    ['演示 2', '传统方法：改进 V2',
     '1) 模型下拉切到"改进 V2（传统）"\n2) 保持"传统 K"=50，点"检测"',
     '检测数 4 个左右，目标被框住，虚警很少（Fa≈4×10⁻⁵）',
     '25 秒'],
    ['演示 3', '基线对比（关键）',
     '1) 切"MPCM（传统）"→ 点"检测"\n2) 切"Top-hat（传统）"→ 点"检测"\n3) 切回"改进 V2（传统）"',
     '同一帧：MPCM 约 161 个框、Top-hat 约 103 个框，成片虚警；改进 V2 只有 4 个',
     '50 秒'],
    ['演示 4', '工作点演示（可跳过）',
     '1) 把"传统 K"从 50 改成 1\n2) 点"检测"',
     '只剩最强的 1 个候选，说明 K 控制"召回—精度"',
     '20 秒'],
    ['演示 5', '连续帧播放',
     '1) 点"播放"看 5~8 秒\n2) 点"暂停"，再用"下一帧"逐帧看 2~3 帧',
     '目标持续被框住、虚警不闪烁',
     '20 秒'],
    ['演示 6', '视频（GUI 内播放）',
     '1) 点"播放视频"（默认加载 detection_3000.mp4）\n2) 看 10~15 秒，需要暂停就再点一次"暂停视频"\n3) 点"↩ 返回图像"回到图像模式（自动重绘当前帧结果）\n4) 可选：点"选择视频"切换到另一段视频',
     '红框=检测、绿圈=真值；播放时视频铺满窗口，状态栏显示帧号',
     '15 秒'],
]

PREP_ROWS = [
    ['环境', '确认项目目录可访问（深度方法在其中的 deep 子目录）'],
    ['启动', 'cd deep  →  python gui.py'],
    ['默认状态', '自动加载 datasets/IRDST-real 的 test 序列（8,130 帧）与 RDIAN_40 权重，模型下拉默认 RDIAN'],
    ['视频', '无需外部播放器：GUI 自带"播放视频/暂停视频"切换与"↩ 返回图像"，默认加载检测视频；也可点"选择视频"切换'],
    ['窗口', '窗口最大化；可设置环境变量 IR_GUI_TOPMOST=1 让窗口置顶'],
    ['备用', '提前用手机或录屏软件录一段 30 秒 GUI 操作视频，以防现场环境异常'],
]

QA_ROWS = [
    ['为什么不用深度学习作为主方法？',
     '显卡只有 4GB，主流网络原文用 24GB 训练；且题目强调"提出改进策略"，传统框架便于做组件级消融。'
     '我们已补做深度对比：深度上限更高，但需 4 万帧标注 + 6.6 小时 GPU。',
     '1.2 节、4.11 节'],
    ['你们是不是只调用了开源模型？',
     'RDIAN 仅作基线，网络结构未改；核心算法改进 V2 的 6 项改进与 TRV 复核模块均为本组提出，'
     'TRV 在基线上带来 +2.1pp F1 / −27% 虚警。',
     '表 1（1.4 节）、4.12 节、PPT 第 21 页'],
    ['目标级 F1 只有 0.515，是不是偏低？',
     '这是高召回工作点的结果：主配置每帧报 6 个候选，精度 0.165。限制候选数后 K=1 时 F1 达 0.829，'
     '与 RDIAN（0.842）仅差 0.013；K=50 时召回 0.958 与 RDIAN（0.966）仅差 0.008。',
     '4.10 节、表 4、图 17'],
    ['参数是怎么定的？会不会过拟合测试集？',
     'k、α、win 在训练集划分出的验证子集上网格搜索确定；测试集 8,130 帧只用于最终评价，'
     '两者无重叠。',
     '3.3 节、4.1 节'],
    ['创新点到底是什么？',
     '四点：① MPCM 增加最小尺度 1；② 双路融合且证明不做 z-score 标准化更好；'
     '③ 局部归一化 + 峰值相对筛选的组合；④ TRV 免训练复核模块。另有 K 工作点分析。',
     '3.2 节、4.5 节、4.12 节'],
    ['为什么视频每帧只显示 3 个候选，而指标用 50 个？',
     '视频是展示口径（K=3，Pd 0.923 / F1 0.614），指标是完整候选口径（K=50，Pd 0.958）。'
     '两者都在 4.10 节给出，对应不同应用场景。',
     '4.7 节、4.10 节'],
    ['算法实时性如何？',
     '传统方法 CPU 单帧 60~100 ms（720×480），主要开销是多尺度 MPCM 的 4 个尺度滤波；'
     '可牺牲一个尺度换取更快速度。',
     '3.3 节、4.1 节'],
    ['与基线的比较是否公平？',
     '同一测试集、同一评估脚本、同一目标级匹配距离（4 像素）；基线的候选占比上限也按其最优配置设置。',
     '4.1、4.2 节'],
    ['失败案例怎么解决？',
     '云边缘虚警用帧间时序一致性抑制；极弱目标漏检用形状/对比度二次判别；'
     '我们也验证了并集融合不可行，说明应作"过滤器"。',
     '4.8 节、4.12 节'],
    ['组内分工如何？',
     '算法实现：马宏宇、王忠晖；消融与指标：杨婷、刘卓杰；文献与报告：唐锐、马宏宇；PPT 与汇报：王思茜、杨婷。',
     'PPT 第 25 页、附录 A'],
]

CMD_ROWS = [
    ['传统方法全量指标', 'cd classic; python scripts\\eval_full_mp.py --workers 8 --k 3.0 --topk 50 --alpha 0.6'],
    ['工作点扫描（K=1/2/3/5）', 'cd classic; python scripts\\eval_full_mp.py --workers 8 --topk 3'],
    ['消融实验', 'cd classic; python scripts\\ablation.py --frames 600'],
    ['3000 帧视频（K=3）', 'cd classic; python scripts\\make_3000_video.py --frames 3000 --display-topk 3'],
    ['TRV 复核实验', 'cd shared; python scripts\\fusion_experiment.py --workers 8 --out results\\fusion'],
    ['传统 GUI（3 种方法）', 'cd classic; python gui.py'],
    ['统一 GUI（4 种方法，答辩用）', 'cd deep; python gui.py'],
    ['工作点演示 K=1', 'cd deep; python gui.py --model "改进 V2（传统）" --k 1'],
    ['深度全量测试', 'cd deep; python test.py --model_names RDIAN --dataset_names IRDST-real --pth_dirs IRDST-real/RDIAN_40.pth.tar'],
    ['重新生成报告', 'python docs\\make_report_docx.py'],
]


def load_slides():
    dirs = [ROOT / 'docs', ROOT.parent / '02_PPT']
    cands = [p for d in dirs if d.is_dir() for p in d.glob('*.pptx')]
    if not cands:
        raise FileNotFoundError('未找到答辩 PPT：请将 .pptx 放到 docs/ 或 ../02_PPT/')
    pptx = max(cands, key=lambda p: p.stat().st_size)
    prs = Presentation(str(pptx))
    out = []
    for i, s in enumerate(prs.slides, 1):
        texts = [sh.text_frame.text.split('\n')[0] for sh in s.shapes
                 if sh.has_text_frame and sh.text_frame.text.strip()]
        note = ''
        if s.has_notes_slide:
            note = s.notes_slide.notes_text_frame.text.strip()
        out.append((i, texts[0] if texts else '', note))
    return out, pptx.name


def main():
    slides, pptx_name = load_slides()
    doc = Document()
    style = doc.styles['Normal']
    style.font.name = 'Times New Roman'
    style.font.size = Pt(10.5)

    # ===== 封面 =====
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run('课程设计答辩讲稿与现场演示手册')
    set_run(r, HEAD_FONT, 22, True, DARK)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = sub.add_run('红外弱小目标检测（第 2 题）· 第 6 组')
    set_run(r, HEAD_FONT, 14, True, RGBColor(0x2E, 0x75, 0xB6))

    info = doc.add_paragraph()
    info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = info.add_run(f'配套 PPT：{pptx_name}（{len(slides)} 页）  ·  汇报 7 分钟 + 提问 3 分钟')
    set_run(r, CN_FONT, 10, False, GRAY)

    # ===== 一、使用说明 =====
    heading(doc, '一、使用说明', 1)
    para(doc, '本手册对应 25 页答辩 PPT。每页给出建议时长、口播稿与 PPT 备注栏内容，'
              '可直接照读或按自己的语速改写。标记含义：★ 主讲页（重点讲透）、'
              '○ 快速带过、△ 时间不足时可跳过（跳过不影响逻辑闭环）。')
    para(doc, '按标记正常讲完约 7 分 30 秒；若需压到 7 分钟以内，优先跳过标 △ 的页面，'
              '并压缩第 7、9、13 页到 10 秒左右。建议在答辩前完整彩排 2 次并计时。')

    total = sum(v[0] for v in SPEECH.values())
    rows = []
    for page, (sec, tag, _text) in SPEECH.items():
        title = next((t for i, t, _n in slides if i == page), '')
        rows.append([f'{page:02d}', title, tag, f'{sec} 秒'])
    table(doc, ['页码', '标题', '标记', '建议时长'], rows,
          widths=[1.4, 7.6, 1.4, 2.4], font_size=9,
          caption=f'表 1  逐页时间分配（合计约 {total} 秒 ≈ {total / 60:.1f} 分钟）')

    # ===== 二、逐页讲稿 =====
    heading(doc, '二、逐页讲稿（含 PPT 备注栏）', 1)
    para(doc, '以下按页码顺序给出。加粗方括号为动作提示（翻页、指图、播放视频），'
              '灰色小字为 PPT 备注栏原文，供参考。', indent=True)

    for page, (sec, tag, text) in SPEECH.items():
        title = next((t for i, t, _n in slides if i == page), '')
        note = next((n for i, _t, n in slides if i == page), '')
        heading(doc, f'第 {page:02d} 页 · {title}（{tag} {sec} 秒）', 3)

        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.first_line_indent = Pt(22)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        r = p.add_run('【口播】')
        set_run(r, CN_FONT, 9.5, True, RGBColor(0x2E, 0x75, 0xB6))
        r = p.add_run(text)
        set_run(r, CN_FONT, 11)

        if note:
            q = doc.add_paragraph()
            q.paragraph_format.space_after = Pt(6)
            q.paragraph_format.left_indent = Cm(0.4)
            q.paragraph_format.line_spacing = 1.25
            r = q.add_run('PPT 备注：')
            set_run(r, CN_FONT, 9, True, GRAY)
            r = q.add_run(note)
            set_run(r, CN_FONT, 9, False, GRAY, italic=True)

    # ===== 三、现场演示 =====
    heading(doc, '三、现场演示手册', 1)
    heading(doc, '3.1 演示前准备（建议提前 10 分钟完成）', 2)
    table(doc, ['项目', '操作'], PREP_ROWS, widths=[2.4, 12.0], font_size=9,
          caption='表 2  演示准备清单')
    para(doc, '注意：GUI 首次启动需要 5~10 秒加载数据与权重（统一界面还要加载 0.88MB 权重到显存），'
              '务必提前打开，避免现场等待。')

    heading(doc, '3.2 演示流程 A：完整版（约 2 分 35 秒）', 2)
    para(doc, '说明：所有方法已合并到 deep 分支的同一个 gui.py 中，'
              '下拉框只有四项（RDIAN、改进 V2、MPCM、Top-hat），无需切换窗口。')
    table(doc, ['序号', '演示内容', '操作步骤', '讲解要点', '时长'], DEMO_ROWS,
          widths=[1.3, 3.0, 6.2, 4.0, 1.4], font_size=8.5,
          caption='表 3  现场演示脚本')

    para(doc, '衔接话术（演示 1 前）："下面用一个真实测试帧，对比深度模型与传统方法。"')
    para(doc, '衔接话术（演示 3 前）："这三种方法在同一帧上的差别非常直观，请老师看红框数量。"')
    para(doc, '衔接话术（演示 6 前）："这是我们按要求制作的 3000 帧检测视频。"')

    heading(doc, '3.3 演示流程 B：精简版（约 55 秒）', 2)
    para(doc, '若时间紧张，只做三步：① 改进 V2 检测一次（4 个框）；② 切 Top-hat 检测一次（上百个框）；'
              '③ 播放视频 10 秒。其余演示内容 PPT 第 16、18 页已有截图，可指图代替。')

    heading(doc, '3.4 演示操作要点', 2)
    for txt in [
        '切换方法前先点"暂停"，否则播放中反复推理会卡顿。',
        '每次点击"检测"后，先看状态栏的"检测 N 个""目标级 PD / FA"，再讲结论。',
        '传统方法在 CPU 上运行（50~70 ms/帧），深度模型在 GPU 上运行（约 54 ms/帧），状态栏会标出 CPU/cuda。',
        '改"传统 K"（1~50）后必须重新点"检测"；深度模型的二值化阈值固定 0.5，与 test.py / inference.py 口径一致。',
        '视频直接在 GUI 里播放：点"播放视频"，看完点"↩ 返回图像"回到检测界面。',
    ]:
        p = doc.add_paragraph(style='List Bullet')
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(txt)
        set_run(r, CN_FONT, 10.5)

    heading(doc, '3.5 应急预案', 2)
    table(doc, ['异常情况', '应对措施'], [
        ['GUI 打不开或报错', '立即切换为播放检测视频，并用 PPT 第 16、18 页截图讲解；不要在台上排查代码'],
        ['RDIAN 权重加载慢/显存不足', '切到"改进 V2（传统）"，纯 CPU 不受影响；或先讲深度结论再看界面'],
        ['传统方法模块找不到', '确认项目根目录的 classic\\src 存在；否则只用 RDIAN 演示'],
        ['投影分辨率低导致看不清', '窗口最大化，只演示"改进 V2 vs Top-hat"两帧对比'],
        ['时间被压缩', '执行演示流程 B（55 秒），其余用 PPT 截图说明'],
    ], widths=[4.6, 9.8], font_size=9.5, caption='表 4  演示应急预案')

    # ===== 四、问答 =====
    heading(doc, '四、答辩问答预案', 1)
    para(doc, '以下 10 个问题按被问概率排序。回答时先给结论，再给数据，最后指出对应材料位置。')
    table(doc, ['可能的问题', '回答要点', '支撑材料'], QA_ROWS,
          widths=[4.2, 9.0, 2.6], font_size=8.5, caption='表 5  常见问题与回答要点')

    # ===== 附录 =====
    heading(doc, '附录  常用命令速查', 1)
    table(doc, ['用途', '命令'], CMD_ROWS, widths=[4.2, 10.2], font_size=8.5,
          caption='表 6  复现与演示命令')

    doc.save(OUT)
    print('saved:', OUT)
    print('slides:', len(slides), 'total speech:', total, 's')


if __name__ == '__main__':
    main()
