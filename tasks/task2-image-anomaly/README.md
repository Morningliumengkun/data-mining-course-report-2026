# 任务二：图像异常检测

对 hazelnut 和 zipper 分别训练基于 ImageNet 预训练 ResNet-18
的正常/异常二分类模型。

## 实验环境

- Python 3.12
- PyTorch 2.6.0+cu124
- TorchVision 0.21.0+cu124
- GPU：Tesla V100-SXM2-32GB
- 输入尺寸：1024×1024
- batch size：2
- 随机种子：42
- DataLoader workers：0

训练和测试默认需要可用的 CUDA GPU。
绘图仅使用已保存的 JSON、CSV，不需要 GPU。

## 环境安装

在独立 Python 环境中安装：

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

若使用已有课程镜像，请先检查版本，不必重复安装 PyTorch。
辅助依赖未记录完整版本锁定，因此不能保证所有环境逐位复现。

## 数据准备

从课程提供的数据源获取 Image_Anomaly_Detection.zip，解压为：

```text
data/Image_Anomaly_Detection/
├── hazelnut/
│   ├── train/good/
│   ├── train/bad/
│   └── test/
├── zipper/
│   ├── train/good/
│   ├── train/bad/
│   └── test/
└── image_anomaly_labels.json
```

原始数据不包含在本仓库中。

## 数据检查

```bash
python train.py check --category hazelnut
python train.py check --category zipper
```

## 训练第二轮模型

```bash
python -u train.py train --category hazelnut --output outputs/reproduced_auc_loss
python -u train.py train --category zipper --output outputs/reproduced_auc_loss
```

首次训练会下载 ImageNet 预训练权重。
也可以通过 --weights 指定提前下载的 TorchVision 官方
ResNet-18 原始权重。

训练中断后，在对应命令末尾添加 --resume。
已完成的训练无需续训。

## 测试

```bash
python train.py eval --category hazelnut --output outputs/reproduced_auc_loss
python train.py eval --category zipper --output outputs/reproduced_auc_loss
```

测试使用最佳检查点保存的验证阈值，不在测试集重新选择阈值。

## 从已保存结果绘图

```bash
python plot_results.py --results outputs/resnet18_1024_auc_loss
```

重新训练后的结果可使用：

```bash
python plot_results.py --results outputs/reproduced_auc_loss
```

## 已保存的实验结果

- outputs/resnet18_1024：第一轮，仅按验证 AUROC 选模型。
- outputs/resnet18_1024_auc_loss：第二轮，AUROC 相同时按较低验证 loss 选模型。

当前 train.py 实现第二轮规则。
第一轮目录为历史结果，不声称当前脚本默认运行能复现第一轮规则。

仓库保留配置、划分、训练记录、指标和逐图预测。
模型检查点没有随仓库上传，因此不能直接对历史目录执行 eval；
如需模型推理，请先重新训练。

第二轮测试结果：

| 类别 | AUROC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| hazelnut | 0.9967 | 0.8364 | 0.6250 | 1.0000 | 0.7692 |
| zipper | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

第二轮是分析首轮结果后开展的探索性改进实验。