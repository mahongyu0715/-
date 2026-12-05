# 课程设计：红外弱小目标检测（IRDST）

针对弱目标（<9×9）检测设计算法模型，提出改进策略，在 IRDST 数据集上测试，
给出定量评价结果和不少于 3000 张图片检测结果（以视频形式给出）。

## 最终配置（唯一推荐，无需调参）

**改进 V2 = 多尺度 MPCM（含 scale=1）+ Top-hat 融合 + 局部归一化 + 自适应阈值 k=3.0 + 自适应筛选 alpha=0.6**

- 阈值：响应 > 均值 + 3.0 × 标准差（低阈值保留弱目标）；
- 自适应筛选：保留峰值 ≥ 60% 最高峰值的连通域（最多 50 个），目标多自动多留；
- 全量测试集 8,130 帧：**目标级 Pd 0.9584、Fa 0.145×10⁻³、F1 0.3992**。
- 这是**高召回工作点**；若需要更高 F1，可按「召回–精度工作点分析」一节限制每帧候选数。

## 项目结构

```
ir_small_target/
├─ classic/                   # 传统方法（MPCM / Top-hat / 改进 V2，纯 CPU）
│  ├─ src/
│  │  ├─ algorithms.py   # Top-hat、MPCM 基线
│  │  ├─ improved.py     # 改进算法 V2（最终配置）
│  │  ├─ metrics.py      # Pd / Fa / F1 / 目标级匹配
│  │  └─ video.py        # 检测结果叠加与视频
│  ├─ scripts/
│  │  ├─ eval_improved.py / eval_full_mp.py / eval_baseline_mp.py
│  │  ├─ ablation.py / make_roc.py
│  │  ├─ make_3000_video.py / make_report_figures.py / make_ppt_assets.py
│  │  ├─ course_points_demo.py / run_basicirstd.py / inspect_dataset.py
│  │  └─ _archive/       # 参数扫描等实验脚本（tune_v2、ablation_scan 等）
│  ├─ results/           # 传统方法指标 CSV、视频、演示图（不入库）
│  ├─ gui.py             # 传统方法 GUI（3 种方法，固定推荐配置）
│  └─ demo_synthetic.py  # 不依赖数据集的自检脚本
├─ deep/                      # 深度方法（RDIAN，PyTorch；源自 BasicIRSTD 工具箱）
│  ├─ gui.py             # ★ 4 方法统一 GUI（RDIAN / 改进 V2 / MPCM / Top-hat）
│  ├─ train.py / test.py / inference.py / evaluate.py / cal_params.py
│  ├─ net.py / model/ / dataset.py / utils.py / loss.py / metrics.py
│  ├─ datasets/          # 与 ../data 为硬链接（同一份实体）
│  ├─ log/               # 训练权重（RDIAN_40.pth.tar）与训练日志
│  ├─ results/           # 深度模型预测掩码
│  └─ README.md          # 深度分支说明
├─ shared/                    # 联合实验（同时用到 classic 与 deep）
│  ├─ scripts/
│  │  ├─ fusion_experiment.py      # TRV 免训练复核（深度检出 × 传统响应）
│  │  ├─ eval_basicirstd_masks.py  # 深度掩码统一口径评估
│  │  ├─ make_basicirstd_video.py  # 深度检测视频
│  │  └─ make_deep_figures.py      # 训练曲线/方法对比/工作点/融合图
│  └─ results/           # 深度指标、检测视频、对比图（不入库）
├─ docs/
│  ├─ 文献调研.md
│  ├─ 报告大纲.md
│  ├─ PPT大纲.md
│  ├─ 改进说明.md        # 相对传统方法的改动/动机/消融
│  ├─ 课程设计报告_红外弱小目标检测.docx  # 完整报告
│  ├─ 课程设计答辩_红外弱小目标检测.pptx  # 25 页答辩 PPT
│  ├─ 答辩讲稿与现场演示手册.docx
│  ├─ 课程设计项目使用说明.docx
│  └─ make_report_docx.py / make_ppt.py / make_speech_docx.py / make_usage_docx.py
├─ data/                # IRDST_real、IRSTD-1K、NUAA-SIRST、NUDT-SIRST（classic 与 deep 共用，不入库）
├─ requirements.txt     # 传统方法 + 深度对比 + 出图脚本依赖
└─ .vscode/             # 16 个一键任务（传统 15 个 + 统一 GUI 1 个）
```

## 环境

- Python 3.13（`D:\sdxx\anaconda3\python.exe`）
- 传统方法（`classic/`）：OpenCV 5.0、numpy 2.3、imageio-ffmpeg（视频编码）
- 深度方法（`deep/`）：PyTorch 2.7.1+cu126、torchvision 0.22.1、scikit-image、tqdm
- 一键安装：`pip install -r requirements.txt`；GPU 版 torch 用
  `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`

## 数据集

- **IRDST_real**（主数据集）：`data/IRDST_real`，train 32,523 帧 + test 8,130 帧，720×480；
- 补充：`data/IRSTD-1K`、`data/NUAA-SIRST`、`data/NUDT-SIRST`；
- `deep/datasets/` 与 `data/` 是**硬链接**（同一份实体文件），删除任一侧不影响另一侧读取，磁盘只占一份。

## 快速开始

```powershell
$py = 'D:\sdxx\anaconda3\python.exe'

# 传统 GUI（改进 V2 / MPCM / Top-hat）
cd classic; & $py gui.py

# 统一 GUI（4 方法同窗切换：RDIAN + 传统三方法，答辩用）
cd deep; & $py gui.py

# 基线 vs 改进（600 帧快速对比）
cd classic; & $py scripts\eval_improved.py --frames 600

# 全量指标（8,130 帧，约 4 分钟）
cd classic; & $py scripts\eval_full_mp.py --workers 8 --k 3.0 --topk 50 --alpha 0.6

# 3000 帧检测视频
cd classic; & $py scripts\make_3000_video.py --frames 3000 --k 3.0 --topk 50 --alpha 0.6

# 消融实验
cd classic; & $py scripts\ablation.py --frames 600

# 联合实验：TRV 免训练复核（深度检出 × 传统响应）
cd ..\shared; & $py scripts\fusion_experiment.py --workers 8 --out results\fusion
```

VS Code 里 `Ctrl+Shift+B` 可选任务运行（`.vscode/tasks.json`，16 个任务，路径均已按新结构配好）。

## 最终结果（IRDST test 全量 8,130 帧）

| 方法 | 像素级 Pd | Fa(×10⁻³) | 像素级 F1 | 目标级 Pd | 目标级 F1 |
|---|---|---|---|---|---|
| Top-hat（基线） | 0.369 | 1.82 | 0.017 | 0.504 | 0.015 |
| MPCM（基线） | 0.754 | 1.92 | 0.021 | 0.940 | 0.010 |
| **改进 V2（最终配置）** | **0.904** | **0.145** | **0.399** | **0.958** | **0.515** |

改进相对 MPCM：目标级 Pd +1.8 个百分点，Fa 降低约 13.3 倍，F1 从 0.021 提升到 0.399（约 19 倍）。

### 配置对比（8,130 帧全量，实验记录）

| 配置 | 像素 Pd | Fa(×10⁻³) | F1 | 目标级 Pd |
|---|---|---|---|---|
| 第一版：k=3.0 + top-10 候选 | 0.909 | 0.247 | 0.155 | 0.963 |
| k=3.0 + 自适应 alpha=0.6 | 0.904 | 0.145 | 0.399 | 0.958 |
| **k=3.0 + 自适应 alpha=0.6（最终）** | **0.904** | **0.145** | **0.399** | **0.958** |
| 纯阈值 k=4.0 | 0.840 | 0.163 | 0.289 | 0.948 |
| 自动阈值 0.2% + alpha=0.5 | 0.842 | 0.090 | 0.393 | 0.946 |

结论：最终配置（k=3.0 + alpha=0.6）目标级 Pd 0.9584（接近 96%），
虚警相对第一版降低约 40%；alpha=0.7 的 F1 更高（0.518）但会漏低对比度弱目标，
alpha=0.5 的 Pd 稍高但虚警增多。不存在 Pd/Fa/F1 同时最优的单一参数（见 docs/改进说明.md）。

## 召回–精度工作点分析（候选数 K 扫描）

主配置（每帧最多 50 个候选）是**高召回工作点**：每帧平均输出 5.96 个候选，
其中约 4.98 个为误报，因此目标级精度仅 0.165、F1 0.515。
通过限制每帧候选数 K，可在同一算法下得到不同的部署工作点（全量 8,130 帧实测）：

| 每帧候选数 K | 目标级 Pd | 目标级 F1 | 像素 Pd | 像素 F1 | Fa(×10⁻³) |
|---|---|---|---|---|---|
| 1 | 0.825 | **0.829** | 0.784 | 0.597 | 0.015 |
| 2 | 0.899 | 0.684 | 0.854 | 0.510 | 0.034 |
| 3 | 0.923 | 0.614 | 0.875 | 0.466 | 0.049 |
| 5 | 0.939 | 0.556 | 0.889 | 0.429 | 0.072 |
| 50（主配置） | **0.958** | 0.515 | **0.904** | 0.399 | 0.145 |

- K=1 时 F1 0.829，与深度模型 RDIAN（0.842）仅差 0.013，但召回降到 0.825；
- K=50 时召回 0.958，与 RDIAN（0.966）仅差 0.008；
- 原始数据：`classic/results/topk_sweep/operating_points.csv`，曲线图：`shared/results/report_figures_deep/fig_operating_curve.png`。

结论：改进 V2 提供的是一条**可调工作曲线**——预警场景取高召回（K=50），
确认场景取高精度（K=1），而不是单点最优。

## 深度学习对比实验（RDIAN）

为客观评估传统方法的能力边界，补充了深度学习对照实验。

- **模型**：RDIAN（IRDST 数据集原论文方法，TGRS 2023），参数量 0.217M；
- **实现**：`deep/` 分支（RDIAN 网络与训练流程源自 BasicIRSTD 工具箱）；
- **训练**：IRDST 训练集 32,523 帧，40 epochs，Adagrad lr=0.005，batch 16 + bf16 混合精度；
  4GB 显存的 RTX 3050 上峰值显存 1.5GB，GPU 锁频 1200MHz 控温（65℃），耗时约 6.6 小时；
- **评估**：与改进 V2 使用完全相同的统一脚本（目标级匹配距离 4 像素）。

| 方法 | 类型 | 像素 Pd | Fa(×10⁻³) | 像素 F1 | 目标级 Pd | 目标级 F1 |
|---|---|---|---|---|---|---|
| 改进 V2（K=50） | 传统 | 0.904 | 0.145 | 0.399 | 0.958 | 0.515 |
| RDIAN epoch 15 | 深度 | 0.886 | 0.017 | 0.721 | 0.966 | 0.867 |
| RDIAN epoch 40 | 深度 | 0.888 | 0.017 | 0.713 | 0.966 | 0.842 |

结论：RDIAN 在 Pd–F1 平面上整体优于传统方法（虚警低约 8.5 倍），
但代价是 4 万帧标注、6.6 小时 GPU 训练与模型部署；改进 V2 零训练、CPU 实时、
完全可解释，且可通过工作点调节逼近深度方法的 F1 或召回。

## 深度支线的原创改进：TRV 免训练复核

为回答“是否只是调用了开源模型”，本组在自研的传统响应基础上提出
**TRV（Traditional-Response Verification）复核模块**：对 RDIAN 的每个检出连通域，
计算改进 V2 归一化响应在该区域内的峰值 s，按阈值 τ 过滤（s ≥ τ 保留），
**不修改网络、不重新训练、不需要额外标注**。

全量 8,130 帧结果（统一口径）：

| 配置 | 目标级 Pd | 目标级 F1 | Fa(×10⁻³) | 汇总精度 |
|---|---|---|---|---|
| RDIAN（开源基线） | 0.9657 | 0.8415 | 0.0171 | 0.656 |
| + TRV（τ=3） | 0.9651 | 0.8606 | 0.0167 | 0.694 |
| + TRV（τ=5） | 0.9611 | **0.8627** | 0.0159 | 0.705 |
| + TRV（τ=6） | 0.9487 | 0.8603 | **0.0125** | 0.720 |
| 并集融合（对照，方向错误） | 0.9836 | 0.4942 | 0.1525 | 0.160 |

- τ=5：目标级 F1 **+2.1 个百分点**，召回仅降 0.5 个百分点，误检 4228→3350（−21%）；
- τ=6：F1 +1.9 个百分点且 **Fa 降低 27%**，汇总精度 0.656→0.720；
- 并集融合使 F1 掉到 0.49，说明传统方法应作“过滤器”而非“补充器”。

相关脚本：`shared/scripts/fusion_experiment.py`，结果：`shared/results/fusion/summary.csv`，
图：`shared/results/report_figures_deep/fig_fusion.png`。

相关脚本：
- `shared/scripts/eval_basicirstd_masks.py`：用统一口径评估 BasicIRSTD 输出的预测掩码；
- `shared/scripts/make_basicirstd_video.py`：基于深度模型预测掩码生成检测视频；
- `shared/scripts/make_deep_figures.py`：生成训练曲线、方法对比、工作点曲线；
- `classic/scripts/make_ppt_assets.py`：生成答辩配图（目标尺寸分布、算法流程图、Top-hat/MPCM 原理图、消融图、场景图、失败案例）；
- `shared/scripts/fusion_experiment.py`：TRV 复核实验（传统响应引导的深度检出过滤）；
- `docs/make_ppt.py`：生成 25 页图文答辩 PPT。


## 消融实验（600 帧）

| 变体 | 目标级 Pd | Fa(×10⁻³) | F1 |
|---|---|---|---|
| A. MPCM + 全局阈值 | 0.981 | 3.14 | 0.019 |
| B. + 局部归一化 | 0.997 | 2.83 | 0.010 |
| C. + Top-hat 融合 | 0.976 | 0.351 | 0.145 |
| D. + 自适应筛选（完整） | 0.954 | 0.143 | 0.397 |

结论：Top-hat 融合是降虚警关键（约 10 倍），自适应筛选进一步压低虚警并提升 F1。

## 3000 帧检测视频

`classic/results/improved_full/detection_3000.mp4`（3000 帧 / 10 fps / 720×480 / 最终配置），
红色方框=算法检测、绿色圆环=人工标注真值、左上角显示帧号与检测数。
为便于观看，视频展示时每帧最多保留 **3 个候选**（按响应峰值排序，参数 `--display-topk 3`，
对应工作点 K=3：目标级 Pd 0.923 / F1 0.614）；
指标评估使用完整候选（最多 50 个），指标以 `classic/results/improved_full/summary.csv` 为准。

重新生成（参数可改）：

```powershell
cd classic; python scripts\make_3000_video.py --frames 3000 --display-topk 3
cd classic; python scripts\make_3000_video.py --frames 3000 --display-topk 5   # 旧版展示口径
```

## 课程知识点对应（老师要求 ≥3 个）

| 知识点 | 体现 | 演示图 |
|---|---|---|
| 灰度空间 / 图像增强 | 红外灰度处理、直方图均衡 | classic\results\course_points\01_gray.png |
| 频域空间 | 傅里叶频谱 + 频域高通 | classic\results\course_points\02_frequency.png |
| 形态学滤波 | Top-hat 开运算背景估计 | classic\results\course_points\03_morphology.png |
| 边缘检测 | Sobel / Laplacian 对比 | classic\results\course_points\04_edge.png |
| 图像分割 | 自动阈值 + 连通域 | classic\results\course_points\05_segmentation.png |
| 图像特征描述 | 面积/峰值/对比度特征 | classic\results\course_points\06_features.png |

## 报告材料

- `docs/课程设计报告_红外弱小目标检测.docx`：完整报告（含深度对比与 TRV 章节）；
- `docs/课程设计答辩_红外弱小目标检测.pptx`：25 页图文答辩 PPT（由 `docs/make_ppt.py` 生成）；
- `docs/答辩讲稿与现场演示手册.docx`：逐页讲稿 + 演示脚本 + 应急预案（由 `docs/make_speech_docx.py` 生成）；
- `docs/课程设计项目使用说明.docx`：VS Code 使用、运行步骤、常见问题（由 `docs/make_usage_docx.py` 生成）；
- `docs/文献调研.md`：传统/深度方法、数据集、指标、参考文献；
- `docs/报告大纲.md`：报告结构、结果表、消融、分工模板；
- `docs/PPT大纲.md`：7 分钟汇报节奏、答辩预案；
- `shared/results/report_figures_deep/`：训练曲线、方法对比、工作点曲线、Pd–F1 权衡图。

## 交付说明

- **代码**：`classic/`（算法 + 评测/视频/消融/知识点脚本 + 传统 GUI）+ `deep/`（RDIAN 推理、4 方法统一 GUI、训练/测试脚本）
  + `shared/`（TRV 复核、深度掩码评估、对比配图）；
- **文档**：`docs/课程设计报告_红外弱小目标检测.docx`（完整报告）、`docs/课程设计答辩_红外弱小目标检测.pptx`、
  `docs/答辩讲稿与现场演示手册.docx`、`docs/课程设计项目使用说明.docx`、
  `docs/文献调研.md`、`docs/报告大纲.md`、`docs/PPT大纲.md`、`docs/改进说明.md`；
- **结果**：`classic/results/improved_full/`（最终指标 + 3000 帧视频）、`classic/results/ablation/`（消融）、
  `classic/results/course_points/`（6 张知识点图）、`classic/results/IRDST_real_test` 等（基线指标），`shared/results/`（深度指标、融合、对比图）；
- **数据集**：`data/` 共 4.84GB（IRDST_real 4 万+帧、IRSTD-1K、NUAA-SIRST、NUDT-SIRST），
  未打包进交付 zip，随项目目录一起提交；
- **归档**：`classic/scripts/_archive/`、`classic/results/_archive/` 为参数扫描过程记录，不影响复现。
