# 方案 3 · ResNet-18 与 Ward 层次聚类

实验 B 在五个种子下的 ARI、NMI 都为 1.0000。方案 3 用同一份 512 维、逐图 L2 归一化的 ResNet-18 特征，固定欧氏距离、Ward 合并准则和 6 个簇。Ward 每次选择使簇内平方和增加最少的一对簇进行合并，固定输入顺序时无需随机初始化。用 6 个簇评估时，真实类别在聚类完成后才读入。 [scikit-learn Ward 文档](https://scikit-learn.org/1.6/modules/generated/sklearn.cluster.AgglomerativeClustering.html)

在 `Cluster` 目录下激活 `cluster` 环境并使用 [实验 B 的依赖](../resnet18_kmeans/requirements.txt)，运行以下命令：

```powershell
$env:TORCH_HOME = Join-Path (Get-Location) 'resnet18_kmeans/.torch'
python -s -m resnet18_ward.run_c
```

B 与 C 共用 `resnet18_kmeans/.feature_cache/embeddings.npz`。加载缓存时检查按序文件名、图片内容、特征提取代码和依赖版本。缓存命中时跳过 ResNet 推理。缓存缺失、失效或损坏时重新提取并保存。

默认运行执行一次 Ward 拟合，输出位于 `resnet18_ward/outputs/`。`metrics.json` 包含 C 的指标、特征缓存状态和读取耗时。Ward 的质量指标来自一次固定划分，JSON 中的标准差为 0 仅表示只有一个结果。逐图簇编号、簇组成和代表样本图与 A、B 使用相同的输出格式。

运行 `python -s -m resnet18_ward.run_c --benchmark` 会额外记录与 B 聚类划分的 ARI 和拟合计时。计时在同一份特征矩阵上单线程运行，预热后重复五次取中位数。B 每次执行其原有的五个种子，每个种子有十次初始化。C 每次执行一次 Ward。计时区间仅包含聚类拟合。这个对照衡量两种实验流程的聚类成本，Ward 的成对距离计算仍会随样本数增长。

## 600 张图的实测结果

| 方案 | 图像特征 | 聚类方法 | ARI | NMI | 轮廓系数 |
| --- | --- | --- | ---: | ---: | ---: |
| A | HSV、LBP、HOG（6142 维） | K-Means | 1.0000 | 1.0000 | 0.6472 |
| B | ResNet-18（512 维） | K-Means | 1.0000 | 1.0000 | 0.6783 |
| C | 与 B 相同的 ResNet-18 特征 | Ward | 1.0000 | 1.0000 | 0.6783 |

B 与 C 的簇划分之间的 ARI 为 1.0000，六个簇均为 100 张。A 与 B 的轮廓系数在不同特征空间中计算，B 与 C 则在同一空间中直接比较。

本机一次计时中，B 的五种子流程耗时中位数为 346.0 毫秒，C 的一次 Ward 拟合为 39.9 毫秒。首次提取并写入缓存耗时 24.24 秒，后续校验图片并读取缓存耗时 0.48 秒。特征复用可同时用于 B 和 C，计时随机器和运行负载变化。
