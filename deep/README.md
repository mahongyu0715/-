# BasicIRSTD（深度分支：RDIAN）

> **本项目中的位置**：深度方法分支，位于 `ir_small_target/deep/`，源自开源工具箱 BasicIRSTD。
> - 所有入口脚本需在**本目录**下运行（相对路径 `./datasets`、`./log`、`./results`）：`cd deep; python gui.py`
> - `deep/datasets/` 与项目根的 `data/` 为**硬链接**（同一份实体文件），磁盘只占一份
> - 传统方法源码在 `../classic/src`，统一 GUI 会以 `importlib` 从那里加载传统算法
> - 联合实验（TRV 复核、统一掩码评估、对比配图）在 `../shared/scripts`

**BasicIRSTD 是一个基于 PyTorch 的开源、易用的红外小目标检测（Infrared Small Target Detection, IRSTD）工具箱。
本工具箱提供了一套简洁的训练/测试流程，并构建了一个用于全面评估现有方法性能的基准（Benchmark）。
BasicIRSTD 可以帮助研究者快速进入红外小目标检测领域，并促进新方法的开发。欢迎向本基准贡献你自己的方法。**

**说明：本仓库会定期更新，敬请关注！**

<br>

## 主要贡献
* **我们提供了一个基于 PyTorch 的开源、易用的 IRSTD 工具箱。**
* **我们在统一的数据集上复现了多种现有方法，并构建了用于性能评估的基准。**
* **我们公开了现有方法的代码、模型与结果，帮助研究者更快地了解该领域。**

<br>

## 更新日志
* **2022 年 4 月 4 日：发布 BasicIRSTD 工具箱。**
* **2023 年 7 月 24 日：更新 BasicIRSTD 工具箱（稳定版）。**

  **代码：修复若干 bug，保证训练结果的稳定性。**
  <br style="line-height:2em">
  **结果：重新复现全部模型，并更新表格中的结果。**
* **2024 年 4 月 19 日：更新 README.md。**

  **新增章节「[编译](#编译)」：补充 ISNet 所需 DCNv2 的编译说明。** <br>
  **新增章节「[训练自己的模型](#训练自己的模型)」：补充自定义模型的使用说明。**
* **2024 年 5 月 11 日：更新 README.md。**

  **更新章节「[资源下载](#资源下载)」：更新预训练模型与结果文件的下载链接。**
<br><br>

## 环境要求
- **Python 3**
- **PyTorch 1.2.0 或更高版本**
- **numpy、PIL、tqdm、shutil**

> Windows 用户提示：若运行时出现 `OMP: Error #15`，本项目各入口脚本（`train.py`/`test.py`/`inference.py`/`evaluate.py`/`cal_params.py`/`gui.py`）已在导入 torch 之前自动设置 `KMP_DUPLICATE_LIB_OK=TRUE`，无需手动配置。
<br><br>

## 数据集
* **NUST-SIRST** &nbsp; [[下载]](https://github.com/wanghuanphd/MDvsFA_cGAN) &nbsp; [[论文]](https://openaccess.thecvf.com/content_ICCV_2019/papers/Wang_Miss_Detection_vs._False_Alarm_Adversarial_Learning_for_Small_Object_ICCV_2019_paper.pdf)
* **SIRST-v1** &nbsp; [[下载]](https://github.com/YimianDai/sirst) &nbsp; [[论文]](https://arxiv.org/pdf/2009.14530.pdf)
* **SIRST-v2** &nbsp; [[下载]](https://github.com/YimianDai/open-deepinfrared) &nbsp; [[论文]](https://arxiv.org/pdf/2212.08472.pdf)
* **NUDT-SIRST** &nbsp; [[下载]](https://github.com/YeRen123455/Infrared-Small-Target-Detection) &nbsp; [[论文]](https://ieeexplore.ieee.org/abstract/document/9864119)
* **IRSTD-1K** &nbsp; [[下载目录]](https://github.com/RuiZhang97/ISNet) &nbsp; [[论文]](https://ieeexplore.ieee.org/document/9880295)
* **NUDT-SIRST-Sea** &nbsp; [[下载]](https://github.com/TianhaoWu16/Multi-level-TransUNet-for-Space-based-Infrared-Tiny-ship-Detection) &nbsp; [[论文]](https://ieeexplore.ieee.org/document/10011449/)
* **IRDST** &nbsp; [[下载]](https://github.com/sun11999/RDIAN) &nbsp; [[论文]](https://ieeexplore.ieee.org/document/10011452/)

**我们使用 SIRST-v1、NUDT-SIRST 和 IRSTD-1K 进行训练与测试。
请先通过 [百度网盘](https://pan.baidu.com/s/1df4LagRRjyNeZSfoIqOuHg?pwd=1113)（提取码：1113）或 [Google Drive](https://drive.google.com/file/d/1LscYoPnqtE32qxv5v_dB4iOF4dW3bxL2/view?usp=sharing) 下载数据集，并把 3 个数据集放到 `./datasets/` 目录下。更多结果将陆续发布！**

* **本项目的目录结构如下：**
  ```
  ├──./datasets/
  │    ├── SIRST-v1
  │    │    ├── images
  │    │    │    ├── XDU0.png
  │    │    │    ├── XDU1.png
  │    │    │    ├── ...
  │    │    ├── masks
  │    │    │    ├── XDU0.png
  │    │    │    ├── XDU1.png
  │    │    │    ├── ...
  │    │    ├── img_idx
  │    │    │    ├── train_SIRST-v1.txt
  │    │    │    ├── test_SIRST-v1.txt
  │    ├── NUDT-SIRST
  │    │    ├── images
  │    │    │    ├── 000001.png
  │    │    │    ├── 000002.png
  │    │    │    ├── ...
  │    │    ├── masks
  │    │    │    ├── 000001.png
  │    │    │    ├── 000002.png
  │    │    │    ├── ...
  │    │    ├── img_idx
  │    │    │    ├── train_NUDT-SIRST.txt
  │    │    │    ├── test_NUDT-SIRST.txt
  │    ├── ...  
  ```
<be>

## 编译
***为 ISNet 编译 DCN***：
1. 进入 `model/ISNet/DCNv2` 目录。
2. 运行 `bash make.sh`，脚本会自动编译 DCNv2 并创建相关文件夹。
3. 若暂不使用 DCNv2，需要在 `model/__init__.py` 中把 ISNet 注释掉。

## 使用命令
### 训练
* **运行 **`train.py`** 可在单 GPU 或多 GPU 上训练网络。在 [dataset_name] 数据集上训练 [model_name] 的示例：**
  ```
  $ python train.py --model_names ACM ALCNet --dataset_names SIRST-v1
  $ CUDA_VISIBLE_DEVICES=0,1 python train.py --model_names ACM ALCNet --dataset_names SIRST-v1
  ```
* **权重与日志会保存到 **`./log/`** 目录，其结构如下：**
  ```
  ├──./log/
  │    ├── [dataset_name]
  │    │    ├── [model_name]_eopch400.pth.tar
  ```

<be>

### 训练自己的模型
* **在 ```./model``` 下新建一个文件夹，把你的模型放进去。**
  ```
  ├──./model/
  │    ├── xxxNet
  │    │    ├── model.py
  ```
* **在 ```model/__init__.py``` 中注册该模型。**
  ```
  from model.ACM.model_ACM import ASKCResUNet as ACM
  ...
  from model.xxxNet.model import net as xxxNet
  ```
* **在 ```net.py``` 中添加该模型。**
  ```
  if model_name == 'DNANet':
     self.model = DNANet(mode='train')
  ...
  elif model_name == 'xxxNet':
     self.model = xxxNet()
  ...
```

### 测试
* **运行 **`test.py`** 进行网络推理与评估。在 [dataset_name] 数据集上测试 [model_name] 的示例：**
  ```
  $ python test.py --model_names ACM ALCNet --dataset_names SIRST-v1
  ```

* **各数据集的 PA/mIoU 与 PD/FA 结果会保存到** **`./test_[当前时间].txt`**<br>
* **网络预测结果会保存到** **`./results/`**，其结构如下：**
  ```
  ├──./results/
  │    ├── [dataset_name]
  │    │   ├── [model_name]
  │    │   │    ├── XDU0.png
  │    │   │    ├── XDU1.png
  │    │   │    ├── ...
  │    │   │    ├── XDU20.png
  ```

### 仅对图像进行推理
* **运行 **`inference.py`** 可只对图像做推理。示例：**
  ```
  $ python inference.py --model_names ACM --dataset_names SIRST-v1
  ```
* **网络预测结果会保存到** **`./results/`**，其结构如下：**
  ```
  ├──./results/
  │    ├── [dataset_name]
  │    │   ├── [model_name]
  │    │   │    ├── XDU0.png
  │    │   │    ├── XDU1.png
  │    │   │    ├── ...
  │    │   │    ├── XDU20.png
  ```

### 评估自己的结果
* **请先把你的结果放到** **`./results/`**，其结构如下：**
  ```
  ├──./results/
  │    ├── [dataset_name]
  │    │   ├── [method_name]
  │    │   │    ├── XDU0.png
  │    │   │    ├── XDU1.png
  │    │   │    ├── ...
  │    │   │    ├── XDU20.png
  ```
* **运行 **`evaluate.py`** 可直接评估。在 [dataset_name] 数据集上评估 [model_name] 的示例：**
  ```
  $ python evaluate.py --model_names ACM --dataset_names SIRST-v1
  ```
* **各数据集的 PA/mIoU 与 PD/FA 结果会保存到** **`./eval_[当前时间].txt`**<br><br>

### 参数量/FLOPs 计算
* **运行 **`cal_params.py`** 计算参数量与 FLOPs。示例：**
  ```
  $ python cal_params.py --model_names ACM ALCNet
  ```
* **各方法的参数量与 FLOPs 会保存到** **`./params_[当前时间].txt`**<br><br>

### GUI 演示
* **运行 **`gui.py`** 可打开交互式演示界面（Tkinter）：选择模型后自动匹配权重，左右对比原始图像与检测结果。**
  ```
  $ python gui.py
  $ python gui.py --model RDIAN --dataset IRDST-real
  $ python gui.py --model RDIAN --dataset IRDST-real --ckpt log/IRDST-real/RDIAN_40.pth.tar
  $ python gui.py --model "改进 V2（传统）" --k 1
  ```
* **模型下拉框合并了两类方法，共 4 项（无需切换窗口）：**
  * **RDIAN**：深度模型，自动匹配 `log/<dataset>/RDIAN_<epoch>.pth.tar`，二值化阈值固定 0.5（与 `test.py` 默认口径一致）；
  * **改进 V2（传统）**、**MPCM（传统）**、**Top-hat（传统）**：调用同级目录 `../classic/src`（即 `D:\course-design\ir_small_target\classic\src`）下的传统算法（纯 CPU），
    其中「传统 K」（1~50）控制改进 V2 每帧保留的候选数，可直接演示召回–精度工作点。
* **界面功能：打开单张图片或整个序列文件夹、逐帧浏览/自动播放、内置视频播放（选择视频 / 播放–暂停 / ↩ 返回图像），状态栏显示目标级 PD、像素级 FA、mIoU、运行时设备（CPU/cuda）与耗时。**
* **预处理与 `dataset.py` 完全一致（PIL `I` 模式 + 数据集归一化 + 32 像素对齐 padding），指标直接复用 `metrics.py`，因此数值与 `test.py` 一致。**

## 基准测试

**我们在上述数据集上对多种方法进行了基准测试，定量评价采用阈值 0.5 下的 mIoU、PD 与 FA 指标。**

**说明：关于现有 IRSTD 方法的详细综述可参考 [Tianfang-Zhang/awesome-infrared-small-targets](https://github.com/Tianfang-Zhang/awesome-infrared-small-targets)。**

### **不同方法取得的 mIoU/PD/FA 指标：**
<br>

<table class="MsoTableGrid" border="0" cellspacing="0" cellpadding="0" style="border-collapse:collapse;border:none;mso-yfti-tbllook:1184;mso-padding-alt:
 0cm 5.4pt 0cm 5.4pt;mso-border-insideh:none;mso-border-insidev:none">
 <tbody><tr style="mso-yfti-irow:0;mso-yfti-firstrow:yes;height:14.2pt">
  <td width="83" rowspan="2" style="width:41.65pt;border:none;border-bottom:solid windowtext 1.0pt;
  mso-border-bottom-alt:solid windowtext .25pt;padding:0cm 5.4pt 0cm 5.4pt;
  height:14.2pt">
  <p class="MsoNormal" align="center" style="text-align:center;line-height:12.0pt;
  mso-pagination:widow-orphan"><b style="mso-bidi-font-weight:normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">方法<o:p></o:p></span></b></p>
  </td>
  <td width="73" rowspan="2" style="width:37.2pt;border:none;border-bottom:solid windowtext 1.0pt;
  mso-border-bottom-alt:solid windowtext .25pt;padding:0cm 5.4pt 0cm 5.4pt;
  height:14.2pt">
  <p class="MsoNormal" align="center" style="text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:normal"><span lang="EN-US" style="font-size:11.0pt;
  mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:
  等线;color:black">参数量<o:p></o:p></span></b></p>
  </td>
  <td width="67" rowspan="2" style="width:34.5pt;border:none;border-bottom:solid windowtext 1.0pt;
  mso-border-bottom-alt:solid windowtext .25pt;padding:0cm 5.4pt 0cm 5.4pt;
  height:14.2pt">
  <p class="MsoNormal" align="center" style="text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:normal"><span lang="EN-US" style="font-size:11.0pt;
  mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:
  等线;color:black">FLOPs<o:p></o:p></span></b></p>
  </td>
  <td width="196" colspan="3" style="width:100.65pt;padding:0cm 5.4pt 0cm 5.4pt;
  height:14.2pt">
  <p class="MsoNormal" align="center" style="text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:normal"><span lang="EN-US" style="font-size:11.0pt;
  mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:
  等线;color:black">SIRST-v1<o:p></o:p></span></b></p>
  </td>
  <td width="196" colspan="3" style="width:100.65pt;padding:0cm 5.4pt 0cm 5.4pt;
  height:14.2pt">
  <p class="MsoNormal" align="center" style="text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:normal"><span lang="EN-US" style="font-size:11.0pt;
  mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:
  等线;color:black">NUDT-SIRST<o:p></o:p></span></b></p>
  </td>
  <td width="196" colspan="3" style="width:100.65pt;padding:0cm 5.4pt 0cm 5.4pt;
  height:14.2pt">
  <p class="MsoNormal" align="center" style="text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:normal"><span lang="EN-US" style="font-size:11.0pt;
  mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:
  等线;color:black">IRSTD-1K<o:p></o:p></span></b></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:1;height:14.2pt">
  <td width="57" style="width:30.0pt;border:none;border-bottom:solid windowtext 1.0pt;
  mso-border-bottom-alt:solid windowtext .25pt;padding:0cm 5.4pt 0cm 5.4pt;
  height:14.2pt">
  <p class="MsoNormal" align="center" style="text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:normal"><span lang="EN-US" style="font-size:11.0pt;
  mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:
  等线;color:black">IoU<o:p></o:p></span></b></p>
  </td>
  <td width="57" style="width:30.0pt;border:none;border-bottom:solid windowtext 1.0pt;
  mso-border-bottom-alt:solid windowtext .25pt;padding:0cm 5.4pt 0cm 5.4pt;
  height:14.2pt">
  <p class="MsoNormal" align="center" style="text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:normal"><span lang="EN-US" style="font-size:11.0pt;
  mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:
  等线;color:black">Pd<o:p></o:p></span></b></p>
  </td>
  <td width="81" style="width:40.65pt;border:none;border-bottom:solid windowtext 1.0pt;
  mso-border-bottom-alt:solid windowtext .25pt;padding:0cm 5.4pt 0cm 5.4pt;
  height:14.2pt">
  <p class="MsoNormal" align="center" style="text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:normal"><span lang="EN-US" style="font-size:11.0pt;
  mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:
  等线;color:black">Fa<o:p></o:p></span></b></p>
  </td>
  <td width="57" style="width:30.0pt;border:none;border-bottom:solid windowtext 1.0pt;
  mso-border-bottom-alt:solid windowtext .25pt;padding:0cm 5.4pt 0cm 5.4pt;
  height:14.2pt">
  <p class="MsoNormal" align="center" style="text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:normal"><span lang="EN-US" style="font-size:11.0pt;
  mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:
  等线;color:black">IoU<o:p></o:p></span></b></p>
  </td>
  <td width="57" style="width:30.0pt;border:none;border-bottom:solid windowtext 1.0pt;
  mso-border-bottom-alt:solid windowtext .25pt;padding:0cm 5.4pt 0cm 5.4pt;
  height:14.2pt">
  <p class="MsoNormal" align="center" style="text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:normal"><span lang="EN-US" style="font-size:11.0pt;
  mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:
  等线;color:black">Pd<o:p></o:p></span></b></p>
  </td>
  <td width="81" style="width:40.65pt;border:none;border-bottom:solid windowtext 1.0pt;
  mso-border-bottom-alt:solid windowtext .25pt;padding:0cm 5.4pt 0cm 5.4pt;
  height:14.2pt">
  <p class="MsoNormal" align="center" style="text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:normal"><span lang="EN-US" style="font-size:11.0pt;
  mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:
  等线;color:black">Fa<o:p></o:p></span></b></p>
  </td>
  <td width="57" style="width:30.0pt;border:none;border-bottom:solid windowtext 1.0pt;
  mso-border-bottom-alt:solid windowtext .25pt;padding:0cm 5.4pt 0cm 5.4pt;
  height:14.2pt">
  <p class="MsoNormal" align="center" style="text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:normal"><span lang="EN-US" style="font-size:11.0pt;
  mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:
  等线;color:black">IoU<o:p></o:p></span></b></p>
  </td>
  <td width="57" style="width:30.0pt;border:none;border-bottom:solid windowtext 1.0pt;
  mso-border-bottom-alt:solid windowtext .25pt;padding:0cm 5.4pt 0cm 5.4pt;
  height:14.2pt">
  <p class="MsoNormal" align="center" style="text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:normal"><span lang="EN-US" style="font-size:11.0pt;
  mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:
  等线;color:black">Pd<o:p></o:p></span></b></p>
  </td>
  <td width="81" style="width:40.65pt;border:none;border-bottom:solid windowtext 1.0pt;
  mso-border-bottom-alt:solid windowtext .25pt;padding:0cm 5.4pt 0cm 5.4pt;
  height:14.2pt">
  <p class="MsoNormal" align="center" style="text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:normal"><span lang="EN-US" style="font-size:11.0pt;
  mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:
  等线;color:black">Fa<o:p></o:p></span></b></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:2;height:14.2pt">
  <td width="83" style="width:41.65pt;border:none;mso-border-top-alt:solid windowtext .25pt;
  padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:14.25pt;mso-pagination:widow-orphan;
  background:whitesmoke"><b style="mso-bidi-font-weight:normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">Top-Hat</span></b><b style="mso-bidi-font-weight:normal"><span lang="EN-US" style="font-size:11.0pt;
  mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:
  宋体;color:#333333;mso-font-kerning:0pt"><o:p></o:p></span></b></p>
  </td>
  <td width="73" style="width:37.2pt;border:none;mso-border-top-alt:solid windowtext .25pt;
  padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="67" style="width:34.5pt;border:none;mso-border-top-alt:solid windowtext .25pt;
  padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;border:none;mso-border-top-alt:solid windowtext .25pt;
  padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">7.142 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;border:none;mso-border-top-alt:solid windowtext .25pt;
  padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">79.841 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;border:none;mso-border-top-alt:solid windowtext .25pt;
  padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">1012.003 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;border:none;mso-border-top-alt:solid windowtext .25pt;
  padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">20.724 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;border:none;mso-border-top-alt:solid windowtext .25pt;
  padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">78.408 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;border:none;mso-border-top-alt:solid windowtext .25pt;
  padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">166.704 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;border:none;mso-border-top-alt:solid windowtext .25pt;
  padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">10.062 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;border:none;mso-border-top-alt:solid windowtext .25pt;
  padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">75.108 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;border:none;mso-border-top-alt:solid windowtext .25pt;
  padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">1432.003 <o:p></o:p></span></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:3;height:14.2pt">
  <td width="83" style="width:41.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:
  normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;
  font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">Max-Median<o:p></o:p></span></b></p>
  </td>
  <td width="73" style="width:37.2pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="67" style="width:34.5pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">1.168 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">30.196 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">55.332 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">4.201 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">58.413 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">36.888 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">7.003 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">65.213 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">59.731 <o:p></o:p></span></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:4;height:14.2pt">
  <td width="83" style="width:41.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:
  normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;
  font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">RLCM<o:p></o:p></span></b></p>
  </td>
  <td width="73" style="width:37.2pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="67" style="width:34.5pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">21.022 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">80.612 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">199.154 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">15.139 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">66.348 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">162.996 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">14.623 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">65.658 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">17.949 <o:p></o:p></span></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:5;height:14.2pt">
  <td width="83" style="width:41.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:
  normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;
  font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">WSLCM<o:p></o:p></span></b></p>
  </td>
  <td width="73" style="width:37.2pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="67" style="width:34.5pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">1.021 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">80.987 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">45846.164 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">0.848 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">74.574 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">52391.633 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">0.989 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">70.026 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">15027.084 <o:p></o:p></span></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:6;height:14.2pt">
  <td width="83" style="width:41.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:
  normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;
  font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">TLLCM<o:p></o:p></span></b></p>
  </td>
  <td width="73" style="width:37.2pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="67" style="width:34.5pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">11.034 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">79.473 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">7.268 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">7.059 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">62.014 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">46.118 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">5.357 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">63.966 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">4.928 <o:p></o:p></span></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:7;height:14.2pt">
  <td width="83" style="width:41.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:
  normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;
  font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">MSLCM<o:p></o:p></span></b></p>
  </td>
  <td width="73" style="width:37.2pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="67" style="width:34.5pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">11.557 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">78.332 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">8.374 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">6.646 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">56.827 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">25.619 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">5.346 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">59.932 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">5.410 <o:p></o:p></span></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:8;height:14.2pt">
  <td width="83" style="width:41.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:
  normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;
  font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">MSPCM<o:p></o:p></span></b></p>
  </td>
  <td width="73" style="width:37.2pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="67" style="width:34.5pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">12.837 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">83.271 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">17.773 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">5.859 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">55.866 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">115.961 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">7.332 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">60.270 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">15.242 <o:p></o:p></span></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:9;height:14.2pt">
  <td width="83" style="width:41.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:
  normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;
  font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">IPI<o:p></o:p></span></b></p>
  </td>
  <td width="73" style="width:37.2pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="67" style="width:34.5pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">25.674 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">85.551 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">11.470 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">17.758 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">74.486 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">41.230 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">27.923 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">81.374 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">16.183 <o:p></o:p></span></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:10;height:14.2pt">
  <td width="83" style="width:41.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:
  normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;
  font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">NRAM<o:p></o:p></span></b></p>
  </td>
  <td width="73" style="width:37.2pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="67" style="width:34.5pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">12.164 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">74.523 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">13.852 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">6.931 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">56.403 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">19.267 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">15.249 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">70.677 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">16.926 <o:p></o:p></span></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:11;height:14.2pt">
  <td width="83" style="width:41.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:
  normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;
  font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">RIPT<o:p></o:p></span></b></p>
  </td>
  <td width="73" style="width:37.2pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="67" style="width:34.5pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">11.048 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">79.077 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">22.612 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">29.441 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">91.850 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">344.303 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">14.106 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">77.548 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">28.310 <o:p></o:p></span></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:12;height:14.2pt">
  <td width="83" style="width:41.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:
  normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;
  font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">PSTNN<o:p></o:p></span></b></p>
  </td>
  <td width="73" style="width:37.2pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="67" style="width:34.5pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">22.401 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">77.953 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">29.109 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">14.848 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">66.132 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">44.170 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">24.573 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">71.988 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">35.261 <o:p></o:p></span></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:13;height:14.2pt">
  <td width="83" style="width:41.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:
  normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;
  font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">MSLSTIPT<o:p></o:p></span></b></p>
  </td>
  <td width="73" style="width:37.2pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="67" style="width:34.5pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">-<o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">10.302 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">82.128 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">1131.002 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">8.341 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">47.399 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">88.102 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">11.432 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">79.027 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">1524.004 <o:p></o:p></span></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:14;height:14.2pt">
  <td width="83" style="width:41.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:
  normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;
  font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black"><a href="https://github.com/YimianDai/open-acm"><span style="text-decoration:
  none;text-underline:none">ACM</span></a><o:p></o:p></span></b></p>
  </td>
  <td width="73" style="width:37.2pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">0.398M<o:p></o:p></span></p>
  </td>
  <td width="67" style="width:34.5pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">0.402G<o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">69.440 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">92.015 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">22.707 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">64.855 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">96.720 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">28.587 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">60.326 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">93.266 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">68.494 <o:p></o:p></span></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:15;height:14.2pt">
  <td width="83" style="width:41.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:
  normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;
  font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black"><a href="https://github.com/YimianDai/open-alcnet"><span style="text-decoration:
  none;text-underline:none">ALCNet</span></a><o:p></o:p></span></b></p>
  </td>
  <td width="73" style="width:37.2pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">0.427M<o:p></o:p></span></p>
  </td>
  <td width="67" style="width:34.5pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">0.378G<o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">61.047 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">87.072 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">55.978 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">61.131 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">97.249 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">29.093 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">58.088 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">92.929 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">74.453 <o:p></o:p></span></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:16;height:14.2pt">
  <td width="83" style="width:41.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:
  normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;
  font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black"><a href="https://github.com/RuiZhang97/ISNet"><span style="text-decoration:none;
  text-underline:none">ISNet</span></a><o:p></o:p></span></b></p>
  </td>
  <td width="73" style="width:37.2pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">0.966M<o:p></o:p></span></p>
  </td>
  <td width="67" style="width:34.5pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">30.618G<o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">70.491 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">95.057 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">67.983 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">81.236 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">97.778 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">6.343 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">61.852 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">90.236 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">31.561 <o:p></o:p></span></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:17;height:14.2pt">
  <td width="83" style="width:41.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:
  normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;
  font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black"><a href="https://github.com/sun11999/RDIAN"><span style="text-decoration:none;
  text-underline:none">RDIAN</span></a><o:p></o:p></span></b></p>
  </td>
  <td width="73" style="width:37.2pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">0.217M<o:p></o:p></span></p>
  </td>
  <td width="67" style="width:34.5pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">3.718G<o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">70.737 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">95.057 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">48.158 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">82.419 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">98.836 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">14.845 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">59.939 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">87.205 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">33.307 <o:p></o:p></span></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:18;height:14.2pt">
  <td width="83" style="width:41.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:
  normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;
  font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black"><a href="https://github.com/YeRen123455/Infrared-Small-Target-Detection"><span style="text-decoration:none;text-underline:none">DNA-Net</span></a><o:p></o:p></span></b></p>
  </td>
  <td width="73" style="width:37.2pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">4.697M<o:p></o:p></span></p>
  </td>
  <td width="67" style="width:34.5pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">14.261G<o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">74.815 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">93.536 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">38.279 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">94.192 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">99.259 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">2.436 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">65.735 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">89.562 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">12.336 <o:p></o:p></span></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:19;height:14.2pt">
  <td width="83" style="width:41.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:
  normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;
  font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black"><a href="https://github.com/zhanglw882/ISTDU-Net"><span style="text-decoration:
  none;text-underline:none">ISTDU-Net</span></a><o:p></o:p></span></b></p>
  </td>
  <td width="73" style="width:37.2pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">2.752M<o:p></o:p></span></p>
  </td>
  <td width="67" style="width:34.5pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">7.944G<o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">75.928 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">96.198 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">38.897 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">91.762 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">98.519 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">3.769 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">65.014 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">93.939 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">26.437 <o:p></o:p></span></p>
  </td>
 </tr>
 <tr style="mso-yfti-irow:20;mso-yfti-lastrow:yes;height:14.2pt">
  <td width="83" style="width:41.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><b style="mso-bidi-font-weight:
  normal"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;
  font-family:&quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black"><a href="https://github.com/danfenghong/IEEE_TIP_UIU-Net"><span style="text-decoration:none;text-underline:none">UIU-Net</span></a><o:p></o:p></span></b></p>
  </td>
  <td width="73" style="width:37.2pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">50.540M<o:p></o:p></span></p>
  </td>
  <td width="67" style="width:34.5pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt"><span lang="EN-US" style="font-size:
  11.0pt;mso-bidi-font-size:13.5pt;font-family:&quot;Segoe UI&quot;,sans-serif;
  mso-fareast-font-family:等线;color:black">54.426G<o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">77.531 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">92.395 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">9.330 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">90.517 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">98.836 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">8.342 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">65.690 <o:p></o:p></span></p>
  </td>
  <td width="57" style="width:30.0pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">91.246 <o:p></o:p></span></p>
  </td>
  <td width="81" style="width:40.65pt;padding:0cm 5.4pt 0cm 5.4pt;height:14.2pt">
  <p class="MsoNormal" align="center" style="margin-top:7.8pt;mso-para-margin-top:
  .5gd;text-align:center;line-height:12.0pt;mso-pagination:widow-orphan"><span lang="EN-US" style="font-size:11.0pt;mso-bidi-font-size:13.5pt;font-family:
  &quot;Segoe UI&quot;,sans-serif;mso-fareast-font-family:等线;color:black">13.475 <o:p></o:p></span></p>
  </td>
 </tr>
</tbody></table>

## 资源下载
* **我们提供了上述方法生成的结果文件，可通过 [百度网盘](https://pan.baidu.com/s/1wXxlqp9R6G5aeBCy2ftl-A?pwd=1113)（提取码：1113）或 [One Drive](https://1drv.ms/f/s!AoFCxCGMfhW6qX3-2B54zKzPGI5b?e=rQoxAs) 下载。**
* **上述方法的预训练模型可通过 [百度网盘](https://pan.baidu.com/s/1mhHz0A-6H38kBBJf9hRY6Q?pwd=1113)（提取码：1113）或 [One Drive](https://1drv.ms/f/s!AoFCxCGMfhW6qX4lS1I9V_B9JCgU?e=y3laRj) 下载。**
<br><br>

## 致谢
**感谢 [Boyang Li](https://github.com/YingqianWang)、[Ruojing Li](https://github.com/TinaLRJ)、[Tianhao Wu](https://github.com/YingqianWang) 和 [Ting Liu](https://github.com/LiuTing20a) 对本仓库相关工作的有益讨论与宝贵建议。**
<br><br>

## 联系方式
**如有关于 BasicIRSTD 的任何问题，欢迎提交 issue 或发送邮件至 [yingxinyi18@nudt.edu.cn](yingxinyi18@nudt.edu.cn)。**
