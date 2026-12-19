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
    1: (10, '★', '各位老师好，我们是第 6 组，汇报题目是《红外弱小目标检测及其多尺度融合改进算法》。下面由我代表小组汇报。'),
    2: (8, '○', '汇报分五个部分：研究背景、算法原理、实验与结果、深度对比，以及总结与展望。'),
    3: (3, '○', '首先进入第一部分——研究背景，介绍检测难点、任务要求、数据集与相关工作。'),
    4: (36, '★', '红外成像靠目标与背景的温差成像，可全天时工作；左下方是安防监控、卫星遥感和海上预警探测三类典型应用。弱小目标通常小于 9×9 像素，没有纹理和形状信息，与背景灰度差异微弱；测试集里 97.1% 的目标符合这一尺寸，平均面积只有 9.9 像素。检测难点有四个：目标小、特征少；信噪比低；云边缘和建筑角点等复杂背景易产生虚警；还要满足低虚警、可解释、CPU 实时。右边是 IRDST 真实场景示例，右下方对应本组完成情况：改进算法 V2 的 6 项改进与消融、IRDST 全量 8,130 帧测试与双口径评价、3,000 帧检测视频，以及 RDIAN 深度对比和 TRV 免训练复核。'),
    5: (28, '★', '数据使用 IRDST 真实子集：训练 32,523 帧、测试 8,130 帧。测试集 8,341 个目标中 97.1% 小于 9×9 像素，平均面积 9.9 像素。评价同时采用像素级和目标级两套口径：目标只有几个像素，像素级指标容易被背景稀释；目标级把每个目标当整体，中心距离不超过 4 像素算命中，对虚警更敏感。'),
    6: (15, '○', '相关工作分传统与深度两条路线。传统方法可解释、CPU 实时、无需训练，但参数敏感、复杂背景下虚警高；深度方法虚警低、精度高，但依赖大规模标注和训练成本。因此我们以传统方法为主线做工程化改进，同时用 RDIAN 做统一口径的深度对照。'),
    7: (3, '○', '下面进入第二部分——算法原理，先看两种传统基线，再看改进算法 V2 的原理框图与改进细节。'),
    8: (18, '★', '先看基线 Top-hat：用 9×9 椭圆结构元做开运算估计背景，再用原图减背景得到 Top-hat 响应，最后用均值加三倍标准差做阈值分割。小目标比结构元小，会被开运算抹掉，相减后被突出；但亮地面、建筑边缘等强边缘会被整体保留，虚警成片。'),
    9: (20, '★', '第二个基线是 MPCM 多尺度局部对比度。它把图像划成 3×3 的 patch，要求中心 patch 的均值比周围 8 个邻域 patch 都亮，因此取 8 个差的最小值；原始实现取尺度 2、3、5，最终对照时基线与改进算法也统一补齐到 1、2、3、5，其中尺度 1 就是我们的 P1。它对弱目标比 Top-hat 更敏感，目标级检出率 0.940；但云边缘和纹理区同样“比周围亮”，虚警率仍有 1.92×10⁻³。'),
    10: (34, '★', '这是改进算法 V2 的总体原理框图，按“响应增强—归一化与阈值—后处理筛选”三段组织，共 6 项改进。第一段：输入灰度图分两路，一路是多尺度 MPCM，P1 加入尺度 1 以补回 1~2 像素极弱目标；另一路是 Top-hat，P2 把两路响应逐像素取最大值融合。第二段：P3 做 31×31 局部归一化，抑制云层等大尺度杂波；P4 在归一化响应上取阈值 C>k，k=3.0，等价于原响应超过局部均值加 k 倍局部标准差。第三段：P6 用 3×3 开运算和 1~200 像素面积筛选去掉噪点与云块；P5 保留峰值不低于最高峰值 0.6 倍的候选，最多 50 个。阈值放宽保召回，后处理收紧保精度，三段的职责被解耦。'),
    11: (22, '★', '展开前两项。P1 在 MPCM 中加入最小尺度 1，覆盖 1~2 像素的极弱目标，600 帧子集目标级 Pd 提升约 0.5 个百分点。P2 把 Top-hat 与 MPCM 两路响应直接逐像素取最大值：两路同为灰度差量纲，可以直接比较；先做 z-score 标准化再融合反而更差（目标级 Pd 0.937 对 0.953），所以采用直接取最大值。融合后 Fa 从 2.83×10⁻³ 降到 0.351×10⁻³，约降 8 倍。'),
    12: (24, '★', '后四项体现解耦思想。P3 在 31×31 窗口内做局部均值/标准差归一化，把响应变成“相对周围亮”的 CFAR 形式；P4 在归一化响应上取阈值 C>k，k=3.0，等价于原响应超过局部均值加 k 倍局部标准差；P5 对连通域按峰值筛选，保留峰值不低于最高峰值 0.6 倍的候选，最多 50 个；P6 用 3×3 开运算加 1~200 像素面积限制去掉噪点和云块。最终全量测试集 Fa 0.145×10⁻³、目标级 Pd 0.958、像素级 F1 比 MPCM 提升约 19 倍。α=0.6 来自验证集网格搜索，0.7 会漏低对比度弱目标，0.5 虚警明显增多。'),
    13: (3, '○', '第三部分进入实验与结果：先看实验设置，再看全量测试、消融、场景可视化与检测视频。'),
    14: (12, '○', '数据为 IRDST 真实子集，720×480 不缩放；V2 参数为尺度 (1,2,3,5)、窗口 31、k=3.0、α=0.6、topk=50、面积不超过 200 像素。传统方法纯 CPU，单帧 60~100 ms、零训练；深度对比在 RTX 3050 4GB 上训练 RDIAN，bf16 混合精度、batch 16、40 轮，峰值显存 3.5GB，耗时约 6.6 小时。所有方法使用同一评估脚本，保证口径一致。'),
    15: (24, '★', '这是核心结果页。全量 8,130 帧测试集上，Top-hat 目标级 Pd 0.504、Fa 1.82×10⁻³；MPCM 目标级 Pd 0.940、Fa 1.92×10⁻³；我们的改进 V2 像素级 Pd 0.904、Fa 0.145×10⁻³、像素级 F1 0.399、目标级 Pd 0.958、目标级 F1 0.515。相对 MPCM，目标级 Pd 提高 1.8 个百分点、虚警降低 13.3 倍；相对 Top-hat，全部指标提升，虚警降低 12.5 倍。'),
    16: (18, '★', '消融实验在测试集前 600 帧上逐项叠加：A 为 MPCM 加全局阈值，B 加局部归一化，C 加 Top-hat 融合，D 加自适应筛选。B→C 使 Fa 从 2.83×10⁻³ 降到 0.351×10⁻³，约降 8 倍，说明 Top-hat 融合是降虚警的关键；C→D 再把 Fa 降到 0.143×10⁻³，像素级 F1 从 0.145 升到 0.397，约提升 2.7 倍；代价是目标级 Pd 从 0.981 略降到 0.954。'),
    17: (18, '★', '左侧是 6 类典型场景，红框是改进 V2 检测、绿色圆环是真值，绝大多数场景都能正确定位目标。右侧是失败案例：漏检主要发生在目标与背景灰度几乎一致、响应图上没有明显峰值的情况；虚警主要来自云边缘、电线杆、建筑角点等单边高对比度结构。后续可以从帧间时序一致性、形状/对比度二次判别和轻量网络复核三个方向改进。'),
    18: (14, '★', '按题目要求制作了 3000 帧检测视频，10 fps、5 分钟，展示时每帧最多显示 3 个候选（对应工作点 K=3，目标级 Pd 0.923、F1 0.614）；同时交付 RDIAN 3000 帧视频作对比。我们还实现了 deep/gui.py 交互界面，可在 RDIAN、改进 V2、MPCM、Top-hat 四种方法间同窗切换并播放视频。'),
    19: (3, '○', '第四部分介绍深度学习对比、TRV 免训练复核以及召回–精度工作点分析。'),
    20: (26, '★', '我们选用 IRDST 原论文方法 RDIAN 做深度对照，参数量 0.217M，由多感受野卷积分支和方向诱导注意力构成，网络结构未修改。工程适配集中在 4GB 显存：batch 16、bf16 混合精度解决 fp16 梯度溢出、GPU 锁频 1200MHz、训练 40 轮约 6.6 小时、峰值显存 3.5GB。统一口径下 RDIAN ep15 目标级 F1 0.867、ep40 为 0.842，Fa 0.017×10⁻³，虚警比 V2 低约 8.5 倍；但它需要约 4 万帧标注和 GPU 训练；ep15 优于 ep40 说明 40 轮已饱和。V2 的优势是零训练、CPU 60~100 ms、完全可解释，两条路线各有价值。'),
    21: (26, '★', '我们并不是只调用了开源模型。针对 RDIAN 的检出结果，我们提出免训练复核模块 TRV：对每个检出连通域 Ωᵢ，取自研归一化响应图 C 的峰值 sᵢ = max C(p)，保留 sᵢ ≥ τ 的检出。τ=5 时目标级 F1 从 0.8415 提升到 0.8627（+2.1 个百分点），误检从 4228 降到 3350（减少 21%）；τ=6 时 F1 提升 1.9 个百分点且 Fa 降低 27%，汇总精度从 0.656 提升到 0.720；τ=10 时召回掉到 0.762，说明阈值不能过高。反过来，把传统候选并进 RDIAN 的并集融合 F1 只有 0.494，说明传统方法更适合做“过滤器”而不是“补充器”。'),
    22: (20, '★', '有人会问目标级 F1 0.515 是不是偏低。实际上这是高召回工作点的结果：主配置每帧平均报 6 个候选，约 5 个是误报，目标级精度 0.165，但召回达到 0.958。限制每帧候选数 K：K=1 时目标级 F1 0.829，与 RDIAN 0.842 只差 0.013；K=50 时召回 0.958，与 RDIAN 0.966 只差 0.008。因此预警场景取 K=50 保召回，确认场景取 K=1 保精度，同一模型无需重训。'),
    23: (3, '○', '最后进入第五部分——总结与展望，归纳结论、讨论不足并汇报小组分工。'),
    24: (20, '★', '总结一下：改进 V2 在全量 8,130 帧上目标级 Pd 0.958、Fa 0.145×10⁻³，相对 MPCM 虚警降低 13.3 倍、像素级 F1 提升约 19 倍；消融验证 Top-hat 融合降虚警约 8 倍、筛选再提 F1 2.7 倍，并提供 K=1~50 工作点；深度对比表明 RDIAN 上限更高但成本高，我们提出的 TRV 免训练复核在 τ=5 时使目标级 F1 再提升 2.1 个百分点、在 τ=6 时使虚警降低 27%。不足是云边缘和亮背景仍有少量虚警、极弱目标可能漏检，后续引入时序一致性、二次判别与轻量网络复核，并在更多公开数据集验证。'),
    25: (8, '★', '最后是小组分工：算法实现与代码开发由马宏宇、王忠晖负责；消融实验、评价指标与工作点分析由杨婷、刘卓杰负责；文献调研、创新点提出与报告撰写由唐锐、马宏宇负责；PPT 制作、汇报与答辩由王思茜、杨婷负责。下方表格给出了各项分工对应的评分维度和成员。'),
    26: (3, '○', '以上就是我们汇报的全部内容。感谢各位老师的指导，请老师们批评指正，谢谢！'),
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
     'TRV 在 τ=5 时带来 +2.1pp 目标级 F1，在 τ=6 时使虚警降低 27%。',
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
    ['工作点扫描（K=1/2/3/5/50）', 'cd classic; foreach ($k in 1,2,3,5,50) { python scripts\\eval_full_mp.py --workers 8 --topk $k --out "results\\topk_sweep\\topk$k" }'],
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
        title = ''
        for sh in s.shapes:
            if not sh.has_text_frame or not sh.text_frame.text.strip():
                continue
            top = sh.top / 914400 if sh.top is not None else 0
            if not (1.15 <= top <= 1.35):
                continue
            max_sz = max((r.font.size.pt if r.font.size else 0)
                         for p in sh.text_frame.paragraphs for r in p.runs) if sh.text_frame.paragraphs else 0
            if max_sz >= 18:
                title = sh.text_frame.text.strip().split('\n')[0]
                break
        if not title:
            best_sz = 0
            for sh in s.shapes:
                if not sh.has_text_frame:
                    continue
                for para in sh.text_frame.paragraphs:
                    for run in para.runs:
                        sz = run.font.size.pt if run.font.size else 0
                        if 25 <= sz <= 45 and run.text.strip() and sz > best_sz:
                            best_sz = sz
                            title = run.text.strip()
        note = ''
        if s.has_notes_slide:
            note = s.notes_slide.notes_text_frame.text.strip()
        out.append((i, title, note))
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
    para(doc, f'本手册对应 {len(slides)} 页答辩 PPT。每页给出建议时长、口播稿与 PPT 备注栏内容，'
              '可直接照读或按自己的语速改写。标记含义：★ 主讲页（重点讲透）、'
              '○ 快速带过、△ 时间不足时可跳过（跳过不影响逻辑闭环）。')
    para(doc, '按标记正常讲完约 7 分钟；若需压到 6 分钟以内，优先跳过标 ○ 的页面'
              '（第 2、3、6、7、13、14、19、23 页）并压缩第 18 页。建议在答辩前完整彩排 2 次并计时。')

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
              '③ 播放视频 10 秒。其余演示内容 PPT 第 17、18 页已有截图，可指图代替。')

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
        ['GUI 打不开或报错', '立即切换为播放检测视频，并用 PPT 第 17、18 页截图讲解；不要在台上排查代码'],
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
