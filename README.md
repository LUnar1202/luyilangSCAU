# 光照变化下的带钢表面缺陷小样本识别

人工智能导论课堂实验。从 mini-ImageNet 基类学习紧凑 ResNet12，在未见自然图像类别与 NEU 带钢缺陷图块上比较普通监督迁移、二阶 MAML 和支持集特征校准。项目包含训练权重、逐任务预测统计、图表和可独立运行的 ONNX 分类器。课堂版使用 48×48 输入，所有训练权重均在本实验内学习。


本提交包内含完整 NEU 工业数据、数据划分、全部实验代码、训练权重和实验结果。安装推理依赖后，桌面识别与实验图表可离线使用。首次从头训练需要补齐 mini-ImageNet 原始图像，详见下文。

## 打开实验

解压整个项目后，在已安装 Python 3.11（含 Tk）的环境中运行 `python -m pip install numpy Pillow onnxruntime psutil`，再运行 `python desktop.py`。Windows 也可在配置好依赖后双击 **打开实验界面.cmd**。桌面版使用 Python 的 Tk 图形组件。

在“缺陷识别”里选择六类样例或打开自己的图块。界面使用源图预览，NEU 示例为 200×200 像素；默认模型将图块缩放到 48×48 做分类。拖动亮度和对比度滑块，可以对照同一张图在两种条件下的预测，右侧按余弦相似度显示调整后图像的六类得分。“实验图表”展示所选实验的对比、消融、召回率和混淆矩阵等结果。默认使用最近一次 48×48 重训结果；要展示主实验的模型，可运行 `python desktop.py --run results/classroom`。

| 想看什么 | 位置 |
|---|---|
| 每种方法的准确率和近似 95% 区间半宽 | [results/classroom/summary.csv](results/classroom/summary.csv) |
| 完整方案减去各对照的配对差值及区间半宽 | [results/classroom/paired.csv](results/classroom/paired.csv) |
| 三个训练种子的结果及样本标准差 | [training_seeds.csv](results/classroom/training_seeds.csv) |
| 单任务准确率、类别与图像索引 | [episodes.csv](results/classroom/episodes.csv)、[episode_indices.npz](results/classroom/episode_indices.npz) |
| 84×84 输入的独立重训、评估与端侧计时 | [resolution84](results/resolution84) |
| 工业样图、主结果、消融、划痕召回率、混淆矩阵与误判个案 | [figures](results/classroom/figures) |
| ONNX 权重、标签、30 张支持图清单、六类查询预测、实测延迟 | [edge](results/classroom/edge) |
| 数据版本、每类实际保留数、去重数与源文件 SHA256 | [manifest.json](data/images_48/manifest.json) |
| 独立检查任务划分、汇总指标和导出一致性 | [audit.json](results/classroom/audit.json) |

## 直接演示端侧识别

在项目根目录打开 PowerShell。安装推理依赖后运行：

```powershell
python edge_infer.py
python edge_infer.py --image results/classroom/edge/example_correct.jpg
python edge_infer.py --image "自己的缺陷图.jpg"
```

第一条命令展示固定查询池首张图的预测，第二条展示首个正确分类样例。对附带的两张图，输出也列出已知标签，便于课堂解释误判与正确分类。

在另一台有 Python 的 Windows 或 Linux 设备，复制 `edge_infer.py` 和整个 `results/classroom/edge` 目录后使用以下命令。输入是一张已截取的带钢缺陷图块。输出是已知六类之一和每类的余弦相似度。类别顺序见 `labels.json`，分数的取值不等同于分类概率。

```console
python -m pip install numpy Pillow onnxruntime psutil
python edge_infer.py --edge results/classroom/edge --image results/classroom/edge/example.jpg
python edge_infer.py --edge results/classroom/edge --benchmark 200 --threads 2
```

第二条推理命令可用于现场演示。最后一条将该设备的计时覆盖保存到传入目录的 `benchmark.json`，在新设备复测时可先复制整个 edge 目录。分类器使用固定支持集，若需更换六类标注样本，可以修改 `export_edge.py` 中的支持样本选择并重新导出。

## 从数据重现实验

推荐 Python 3.11。在新环境中先安装与计算设备匹配的 PyTorch 2.6.0，再安装其余依赖。下面给出本次使用的 Windows CUDA 12.4 环境。CPU 也能运行同一套脚本。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py --out results/reproduction
```

首次运行上述训练命令时，程序会从 Kaggle 下载 mini-ImageNet 归档到 `data/raw/mini.zip`（151,826,514 字节）。若电脑无法访问 Kaggle，可将完整版项目已有的 `data/raw/mini.zip` 复制到相同位置，或从下方数据来源获取。NEU 归档和三个划分 CSV 已随包提供。

数据准备逐项匹配 mini-ImageNet 文件名，检查类数、条目数、集合互斥，并按解码后的 RGB 内容清除完全重复的图像。新目录运行会沿用相同协议，已有完整阶段检查点会被复用。要从头训练或换种子，指定新的输出目录。

```console
python repeat_seeds.py --out results/reproduction --seeds 2027 2028
python run.py --out results/reproduction84 --size 84
```

第一个命令基于主实验配置重训两个附加种子，逐项检查评估任务索引完全一致，并计算三个种子的准确率均值与样本标准差。第二个命令采用相同训练预算和评估任务，单独检验输入分辨率。需要扩大训练预算时，可另设输出目录并传入 `--pre-steps 2500 --branch-steps 800 --episodes 600 --query 15`。项目主实验采用 `results/classroom/config.json` 中记录的实际配置。复现固定训练种子、样本与任务生成规则；不同硬件和算子版本可能产生数值差异。

### 分阶段运行

```console
python prepare.py
python train.py
python evaluate.py
python export_edge.py
python edge_infer.py --benchmark 200
python figures.py
python case_study.py
python verify.py
```


各阶段用 `--out` 指定实验结果目录，端侧推理用 `--edge` 指定模型目录。

## 方法与任务边界

**网络与训练。** 四个残差块，每块三层 3×3 卷积，宽度 16/24/40/64，使用 GroupNorm、最大池化和全局平均池化。三条分支先共享基类监督预训练。普通和对齐分支从同一检查点开始，使用相同批次和增强。普通方法对原图和增强图使用分类交叉熵；对齐分支加上通道均值差平方、标准差差平方，以及同图跨视图的余弦距离。MAML 使用五类线性头和一整网内循环梯度步，按查询交叉熵反传精确二阶元梯度。MAML 的元训练步与普通分支的批次步计算量不同。

**任务校准。** 每个基类固定抽 16 张原图估计各通道参考均值 μᵦ 和方差 vᵦ。每个任务仅用五类原始支持特征估计 μₛ、vₛ。取 μ = (μᵦ + μₛ)/2，v = (vᵦ + vₛ)/2 + (μᵦ − μₛ)²/4。支持与查询均按 (z − μ)/√(v + 0.0001) 变换并做 L2 归一化。该方差来自整个支持任务，即使每类只有一张也可估计。查询集不参与估计均值、方差或原型。

**视图更新。** 支持图采用“亮度、对比度”系数 (1,1)、(0.8,0.85)、(1.2,1.15)。令 uᵥ 是某视图归一化后的特征，视图权重为 softmax(cos(uᵥ,u₀)/0.1)。每张图先聚合视图，再对同类图取平均、归一化得到原型。待检图仅编码一次。

| CSV 方法名 | 训练对齐 | 任务均值方差校准 | 形成原型的支持视图 |
|---|---|---|---|
| ResNet12 | 无 | 无 | 原图 |
| MAML | 元训练 | 无 | 全网梯度适配和线性分类头 |
| Align-only | 有 | 无 | 原图 |
| Cal-only | 有 | 有 | 原图 |
| Cal-equal | 有 | 有 | 三视图等权 |
| Cal-weighted | 有 | 有 | 三视图按稳定性加权 |
| NoAlign-full | 无 | 有 | 三视图按稳定性加权 |

**评估。** 五类任务均衡抽样，每类 1 张或 5 张支持图、10 张查询图。mini-ImageNet 测试类和 NEU 各评估 200 个任务/shot，mini 验证类各 40 个。所有方法复用同一任务，NEU 各光照条件复用同一张查询图。单任务准确率先逐任务求均值，再用 1.96 × 任务间标准差 / √任务数计算近似区间半宽。比较方法时先计算每个任务内的准确率差，再对差值求区间。一次训练的区间反映任务抽样波动；training_seeds.csv 另外给出三个独立训练种子的结果，同一生产批次以外的波动仍需现场测量。CSV 中准确率和区间均使用 0～1 单位，课堂报告换算为百分数。

**部署。** ONNX 导出固定六类各五张支持图片构成的模型，包含输入归一化、骨干、任务校准和全部原型。对应查询池单独评估。脚本验证全部查询图的 PyTorch 与 ONNX 分类一致，最大分数绝对差限制为 1e-4。基准区分纯推理以及内存 JPEG 解码、缩放到推理的端到端时延，并记录进程 RSS。现场相机采集和缺陷定位需要额外系统。

## 数据和方法来源

- mini-ImageNet 类别划分与文件清单。[Ravi 与 Larochelle 的代码](https://github.com/twitter-research/meta-learning-lstm/tree/master/data/miniImagenet) · [84 像素图像归档](https://www.kaggle.com/datasets/arjun2000ashok/miniimagenet)
- 带钢缺陷图像及原始文献。本项目读取 NEU-DET 图块与目录标签，忽略目标框。[东北大学数据主页](https://faculty.neu.edu.cn/songkc/en/zdylm/263265/) · [使用的 NEU 镜像](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database)
- 梯度型元学习。[Finn 等，ICML 2017](https://proceedings.mlr.press/v70/finn17a.html)
- 原型分类。[Snell 等，NeurIPS 2017](https://papers.nips.cc/paper/6996-prototypical-networks-for-few-shot-learning)
- 以基类统计辅助新类分布估计的研究背景。本项目采用混合矩标准化与支持视图加权。[Yang 等，ICLR 2021](https://arxiv.org/abs/2101.06395)
