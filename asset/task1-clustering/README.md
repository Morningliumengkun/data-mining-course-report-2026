# 图像聚类

将 Cluster.zip 中 Cluster 目录下的 dataset/ 和 cluster_labels.json 放在本目录。使用 Python 3.13，运行以下 PowerShell 命令。第二个依赖清单已引用第一个实验的依赖。

```powershell
python -m pip install -r resnet18_kmeans/requirements.txt
$env:TORCH_HOME = Join-Path (Get-Location) 'resnet18_kmeans/.torch'
python -s -m hsv_lbp_hog_kmeans.run_a
python -s -m resnet18_kmeans.run_b
python -s -m resnet18_ward.run_c --benchmark
```

A 使用 HSV、LBP 和 HOG，B 和 C 共用 ResNet-18 特征。首次获取预训练权重需要联网。各实验写入自己的 outputs 子目录。
