# 深度方法分支：RDIAN

> 本分支位于 `ir_small_target/deep/`，网络结构与训练/测试流程源自开源工具箱 BasicIRSTD
> （https://github.com/YingqianWang/BasicIRSTD），使用的模型为 IRDST 数据集原论文方法 RDIAN
> （Sun et al., TGRS 2023）。原版英文 README 见 `README_en.md`。

## 本分支的用途

- 作为课程设计中深度学习路线的对照实验（RDIAN，参数量 0.217M）；
- 提供四种方法同窗切换的演示 GUI（`deep/gui.py`：RDIAN / 改进 V2 / MPCM / Top-hat）；
- 输出预测掩码供 `../shared/scripts/` 中的统一口径评估与 TRV 复核实验使用。

## 目录结构

```
deep/
├─ train.py / test.py / inference.py / evaluate.py / cal_params.py   # 训练、测试、推理、评估、参数量统计
├─ gui.py                      # 4 方法统一 GUI（传统方法源码来自 ../classic/src）
├─ net.py / model/             # 网络定义（含 RDIAN 及其它 BasicIRSTD 模型）
├─ dataset.py / utils.py / loss.py / metrics.py
├─ datasets/                   # 与项目根 ../data 为硬链接（同一份实体文件）
├─ log/                        # 训练权重与日志（RDIAN_40.pth.tar 等，不随交付代码提供）
├─ results/                    # test.py / inference.py 输出的预测掩码（不随交付代码提供）
└─ .vscode/tasks.json          # 训练任务（VS Code 任务）
```

## 环境

Python 3.13，PyTorch 2.7.1+cu126、torchvision 0.22.1、scikit-image、tqdm（见根目录 `requirements.txt`）。

## 数据

- `deep/datasets/` 与项目根 `data/` 是硬链接，磁盘只占一份；
- 使用 `IRDST-real`：train 32,523 帧、test 8,130 帧，720×480。

## 常用命令

以下命令在 `deep/` 目录下执行（脚本使用相对路径 `./datasets`、`./log`、`./results`）：

```powershell
cd deep

# 训练 RDIAN（IRDST-real，40 epochs，RTX 3050 4GB 上峰值显存约 3.5GB，耗时约 6.6 小时）
python train.py --model_names RDIAN --dataset_names IRDST-real --batchSize 16 --threads 4 --nEpochs 40 --intervals 1 --saveInterval 5 --evalFrames 800 --optimizer_name Adagrad --lr 0.005

# 测试（权重路径相对 ./log/）
python test.py --model_names RDIAN --dataset_names IRDST-real --pth_dirs IRDST-real/RDIAN_40.pth.tar

# 无标注推理
python inference.py --model_names RDIAN --dataset_names IRDST-real --pth_dirs IRDST-real/RDIAN_40.pth.tar

# 参数量 / FLOPs
python cal_params.py --model_names RDIAN

# 统一 GUI（RDIAN 与三种传统方法同窗切换）
python gui.py
```

## 结果口径

- `test.py` 输出预测掩码到 `results/IRDST-real/RDIAN/`，二值化阈值默认 0.5；
- 与改进 V2 的统一口径评估、TRV 免训练复核见 `../shared/scripts/eval_basicirstd_masks.py` 与 `../shared/scripts/fusion_experiment.py`；
- 统一 GUI 的状态栏指标直接复用 `metrics.py` 的 PD_FA / mIoU，与 `test.py` 口径一致。
