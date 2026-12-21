# 2026 年秋季学期《数据挖掘导论》小组作业

本组完成了四项必做任务，并选做拓展任务二「企业财务问答 Agent 系统」。[课程报告主文件](main.tex) 汇总五项实验及小组分工。[独立代码包](asset.zip) 包含运行脚本、依赖清单和各任务说明。

| 任务 | 代码与运行说明 | 报告与实验结果 |
|---|---|---|
| 任务一 · 图像无监督聚类 | [三种聚类方案](asset/task1-clustering/) | [正文](tasks/task1-clustering/report.tex) · [图表](tasks/task1-clustering/figures/) |
| 任务二 · 图像异常检测 | [ResNet-18 训练与评估](asset/task2-image-anomaly/) | [正文](tasks/task2-image-anomaly/report.tex) · [两轮实验记录](tasks/task2-image-anomaly/outputs/) |
| 任务三 · 时间序列预测 | [气象预测与滚动验证](asset/task3-forecasting/) | [正文](tasks/task3-forecasting/report.tex) · [最终指标](tasks/task3-forecasting/outputs/improved/metrics.json) |
| 任务四 · 无监督疾病判断 | [甲状腺异常检测](asset/task4-thyroid/) | [正文](tasks/task4-thyroid/report.tex) · [九种模型对比](tasks/task4-thyroid/outputs/model_comparison.csv) |
| 拓展任务二 · 企业财务问答 | [FinanceQA Agent](asset/extension/) | [正文](tasks/extension/report.tex) · [评分及调用记录](tasks/extension/results/) |

## 复现准备

以下命令适用于 Windows PowerShell。先克隆仓库，或在已有仓库根目录直接从 `$repo` 一行开始。使用课程提供的原始数据，将所需文件放入仓库同级的 `DM_2026_Dataset` 目录。如果数据保存在别处，将 `$data` 改为该目录的绝对路径。

```powershell
git clone https://github.com/Morningliumengkun/data-mining-course-report-2026.git
Set-Location data-mining-course-report-2026
$repo = (Get-Location).Path
$data = (Resolve-Path ../DM_2026_Dataset).Path
```

在同一 PowerShell 窗口任选下方任务执行。各任务在自己的 `asset/` 子目录创建独立虚拟环境，使用 Windows Python 启动器 `py` 选择版本。任务一和拓展任务二使用 Python 3.13，任务二至四使用 Python 3.12。首次安装依赖和下载图像模型预训练权重需要联网。复现输出保存在对应代码目录，便于与 `tasks/` 中的原始记录比较。

## 任务一 · 图像无监督聚类

使用 `Cluster.zip` 中的 600 张图像。依次运行手工特征 + K-Means、ResNet-18 + K-Means、ResNet-18 + Ward。后两种方法共享图像特征缓存。

```powershell
Set-Location "$repo/asset/task1-clustering"
py -3.13 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r resnet18_kmeans/requirements.txt
& $python -m zipfile -e "$data/Cluster.zip" unpack
Copy-Item unpack/Cluster/dataset,unpack/Cluster/cluster_labels.json -Destination . -Recurse -Force
$env:TORCH_HOME = Join-Path (Get-Location) 'resnet18_kmeans/.torch'
& $python -s -m hsv_lbp_hog_kmeans.run_a
& $python -s -m resnet18_kmeans.run_b
& $python -s -m resnet18_ward.run_c --benchmark
```

查看三个模块各自的 `outputs/metrics.json`。报告中三种方案的 ARI、NMI 均为 1，轮廓系数依次为 0.6472、0.6783、0.6783。计时结果随硬件和负载变化。

## 任务二 · 图像异常检测

使用 `Image_Anomaly_Detection.zip`。以下命令按报告第二轮的规则选择模型，验证 AUROC 相同时优先选择验证损失较低的模型。完整训练默认使用 CUDA GPU，历史权重未随仓库分发。

```powershell
Set-Location "$repo/asset/task2-image-anomaly"
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
& $python -m pip install -r requirements.txt
& $python -m zipfile -e "$data/Image_Anomaly_Detection.zip" data
foreach ($category in 'hazelnut','zipper') {
    & $python train.py check --category $category
    & $python -u train.py train --category $category --output outputs/reproduced_auc_loss
    & $python train.py eval --category $category --output outputs/reproduced_auc_loss
}
& $python plot_results.py --results outputs/reproduced_auc_loss
```

查看 `outputs/reproduced_auc_loss/<类别>/test_metrics.json`。第二轮榛子误报 9 张、拉链误报 0 张，两类均无漏检。仅查看历史结果时，可直接打开[榛子指标](tasks/task2-image-anomaly/outputs/resnet18_1024_auc_loss/hazelnut/test_metrics.json)和[拉链指标](tasks/task2-image-anomaly/outputs/resnet18_1024_auc_loss/zipper/test_metrics.json)，无需 GPU。

## 任务三 · 时间序列预测

使用 `weather.csv`，以过去 12 个时间点的 21 项指标预测十分钟后的二氧化碳浓度。先训练基础模型，再执行三折滚动验证和最终评估，最后复算指标。下方指定了[原实验环境](tasks/task3-forecasting/outputs/environment.json)中的主要依赖版本，避免 NumPy 版本差异影响风向特征的计算精度。

```powershell
Set-Location "$repo/asset/task3-forecasting"
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt numpy==1.26.4 pandas==2.3.3 scikit-learn==1.8.0 torch==2.10.0
& $python train.py --data "$data/weather.csv"
& $python improve.py --data "$data/weather.csv"
& $python verify.py --data "$data/weather.csv"
```

核对 `outputs/improved/metrics.json` 和验证脚本的 `PASS` 输出。报告选用 15 叶梯度提升树，测试 RMSE 为 3.3159 ppm，较持久性基线降低 5.47%。

## 任务四 · 无监督疾病判断

直接读取 `thyroid.zip`，无需解压。脚本仅用正常训练样本拟合模型和校准阈值，使用测试标签评估九种配置。

```powershell
Set-Location "$repo/asset/task4-thyroid"
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python train.py --data "$data/thyroid.zip"
& $python verify.py --data "$data/thyroid.zip"
```

查看 `outputs/model_comparison.csv` 和验证脚本的 `PASS` 输出。多尺度近邻模型检出 94 个患病样本中的 89 个，召回率为 94.68%，精确率为 46.60%。

## 拓展任务二 · 企业财务问答 Agent

使用 `FinanceQA.zip`。先离线解压课程数据、重建索引并核对历史工具调用。Python 自带的 SQLite 需要支持 FTS5。

```powershell
Set-Location "$repo/asset/extension"
py -3.13 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install beautifulsoup4==4.13.4
& $python verify_offline.py --archive "$data/FinanceQA.zip" --rebuild
```

离线核验应匹配 791 次历史工具调用，并完成三组各 37 题的模拟作答和格式检查。此步骤无需密钥，不生成新的模型评分。

如需复跑报告中的在线训练实验，先按[配置说明](asset/extension/README.md)在当前目录创建本地 `.env`，配置 OpenRouter 地址、模型 `deepseek/deepseek-v4.1-flash-1214` 和个人密钥。以下命令会向外部服务发送作答与评分所需数据，并产生 API 费用。请勿提交密钥。

```powershell
& $python ds.py pilot
& $python ds.py enhanced
```

预实验的 3 题不重复计入完整批次。[最新 V3 训练记录](tasks/extension/results/train_enhanced_api_20261218_180259_135568/)中，37 题有 33 题获支持（89.19%）。[历史正式测试](tasks/extension/results/test_enhanced_api_20261218_112230_300058/)使用 `deepseek-flash`，支持率为 17/19（89.47%）。上述命令不会重新运行正式测试。

## 编译课程报告

安装含中文支持的 TeX Live，在仓库根目录使用 `latexmk` 调用 pdfLaTeX 和 BibTeX。[latexmkrc](latexmkrc) 已配置本地字体与参考文献路径。

```powershell
Set-Location $repo
latexmk -pdf -synctex=1 -outdir=build-course-report main.tex
```

生成文件为 `build-course-report/main.pdf`。在 VS Code 中使用 LaTeX Workshop 时，选择 `latexmk (pdflatex)` 配方，模板要求使用 pdfLaTeX。
