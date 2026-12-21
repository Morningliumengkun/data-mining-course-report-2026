# 实验 A · 传统图像特征与 K-Means

在 `Cluster` 目录打开终端，使用已创建的 Conda `cluster` 环境。实验已在 64 位 Python 3.13 下验证。

```powershell
conda activate cluster
python -s -m pip install -r hsv_lbp_hog_kmeans/requirements.txt
python -s -m hsv_lbp_hog_kmeans.run_a
```

`data_io.py` 从 `Cluster/dataset/` 读取 PNG，并通过 `Cluster/cluster_labels.json` 按文件名查找类别。`features.py` 将图像缩放到 224×224，分别计算 48 维 HSV、10 维 LBP、6084 维 HOG。三个向量各自进行 L2 归一化，随后拼接为 6142 维特征。

`run_a.py` 固定聚类数为 6，使用 K-Means++ 初始化，每个种子执行 10 次初始化，并使用种子 0、1、2、3、42 运行五组实验。聚类完成后才读取真实类别。`evaluate.py` 计算 ARI、NMI 和欧氏距离轮廓系数，并导出结果。

默认结果写入 `hsv_lbp_hog_kmeans/outputs/`。可通过 `--output-dir <目录>` 指定其他位置。

| 文件 | 内容 |
| --- | --- |
| `metrics.json` | 方法配置、每个种子的指标和惯性，以及五组指标的均值和总体标准差 |
| `assignments.csv` | 代表性运行中每张图片的簇编号和真实类别 |
| `cluster_counts.csv` | 代表性运行中各簇包含的真实类别数量 |
| `representatives.png` | 代表性运行中每个簇距中心最近的最多 4 张图片 |

代表性运行按簇内平方和最小选出。聚类编号用于区分簇，ARI 和 NMI 衡量簇划分与真实类别的一致性，轮廓系数衡量当前特征空间中的簇内紧密度与簇间分离度。后续方法可以读取同一数据集并采用相同的指标和输出字段，以便汇总比较。
