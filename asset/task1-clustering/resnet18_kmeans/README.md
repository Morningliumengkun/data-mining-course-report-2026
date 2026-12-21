# 实验 B · 预训练 ResNet-18 与 K-Means

在 `Cluster` 目录打开终端并激活 Conda 的 `cluster` 环境。使用 Python 3.13 和 PyTorch CPU 版。

```powershell
conda activate cluster
python -s -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
python -s -m pip install -r resnet18_kmeans/requirements.txt
$env:TORCH_HOME = Join-Path (Get-Location) 'resnet18_kmeans/.torch'
python -s -m resnet18_kmeans.run_b
```

首次运行会下载 TorchVision 官方 `ResNet18_Weights.IMAGENET1K_V1` 权重并缓存到 `.torch/`，后续运行会复用权重。模型按权重对应的预处理将 RGB 图像缩放、中心裁剪到 224×224，并使用 ImageNet 的均值和标准差进行归一化。冻结模型，在推理模式下读取分类层之前的 512 维全局平均池化向量，并对每张图的向量做 L2 归一化。 [TorchVision ResNet-18 文档](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

实验 B 读取与 A 相同的图片，并共用 K-Means 和评估入口。两个实验均固定 6 簇，使用 K-Means++，每个种子执行 10 次初始化，种子为 0、1、2、3、42。聚类完成后，按文件名读取真实类别，计算 ARI、NMI 和欧氏距离轮廓系数。比较两种特征时以 ARI、NMI 为主，轮廓系数用于描述各自特征空间中的簇结构。

B 与 [实验 C](../resnet18_ward/README.md) 共用 `.feature_cache/embeddings.npz`。缓存通过按序文件名、图片内容和特征提取实现识别输入，输入变化时重新提取。

默认结果写入 `resnet18_kmeans/outputs/`，包括 `metrics.json`、`assignments.csv`、`cluster_counts.csv` 和 `representatives.png`。可通过 `--output-dir <目录>` 指定其他位置。
