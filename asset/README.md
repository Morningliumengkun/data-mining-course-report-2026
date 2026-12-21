# 数据挖掘导论 · 五项实验代码

此目录可以单独打包。报告仓库基线为 5c9b4e5，含本地离线复现修订，任务一代码来自同一课程工作区的 Cluster。保留源程序、依赖、配置样例、操作说明和训练工具回放参数与摘要。课程数据、模型、缓存、历史结果与密钥单独保管。拓展任务为按报告补全的版本，具体差异见其说明。

| 目录 | 数据 | 入口 |
| --- | --- | --- |
| [任务一](task1-clustering/README.md) | Cluster.zip | 三个聚类模块 |
| [任务二](task2-image-anomaly/README.md) | Image_Anomaly_Detection.zip | train.py、plot_results.py |
| [任务三](task3-forecasting/README.md) | weather.csv | train.py、improve.py、verify.py |
| [任务四](task4-thyroid/README.md) | thyroid.zip | train.py、verify.py |
| [拓展二](extension/README.md) | FinanceQA.zip | verify_offline.py（离线）、ds.py（联网） |

先进入对应任务目录，再按各自 README 操作。建议分开建环境，特别是任务一和任务二的 PyTorch 版本不同。使用课程原始数据文件名。模型验证脚本应读取自己训练生成的文件。任务二历史模型权重未随课程仓库分发，复现时先训练。正式提交另附报告、分工、仓库链接，FinanceQA 的预测、日志和独立评测记录保留在原报告仓库 tasks/extension/results。
