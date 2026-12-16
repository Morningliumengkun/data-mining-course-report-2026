# 任务三：时间序列 CO₂ 单步预测

已完成作业 3.0–3.3：形式化描述、数据清洗与时序划分、标准化和滑动窗口、模型训练与比较、测试评估、误差分析、报告图表与 LaTeX 正文。

本目录只负责任务三。`report.tex` 已由仓库根目录 `main.tex` 引入；其他成员章节、作者姓名和小组分工比例保持原有模板，汇总时由小组填写。

## 环境和运行

在仓库根目录执行（Python 3.10 或更高版本；实测 Python 3.12.2、CPU）：

```powershell
python -m venv tasks/task3-forecasting/.venv
tasks/task3-forecasting/.venv/Scripts/python -m pip install -r tasks/task3-forecasting/requirements.txt
tasks/task3-forecasting/.venv/Scripts/python tasks/task3-forecasting/train.py --data "D:/2026work/DataMining/DM_2026_Dataset/weather.csv"
```

macOS/Linux 可用 `python3 -m venv .venv`，随后以 `.venv/bin/python` 执行安装及上述脚本。将 `--data` 改成自己的原始文件路径。数据不上传仓库，SHA-256 应为 `90728eb9d1be1070f4a35f39bdb38ab4dabf45eacaefbf28556eb2774193c6cb`。

实测依赖版本见 `outputs/environment.json`；依赖文件给出兼容版本范围，不同版本或硬件可能导致小幅数值差异。固定随机种子 42、CPU 四线程、PyTorch 确定性算法。默认 GRU 上限 40 轮、验证集早停耐心 6，实际最佳为第 8 轮、第 14 轮结束。运行自动生成 `outputs/` 和 `figures/`；`--output` 可另存结果，图表仍更新本目录 `figures/`。

## 实验协议

- 输入严格为过去 12 点 × 21 指标，包含历史 CO₂；目标是下一点 CO₂，单位 ppm。日期只用于排序、检查连续性与划分，不输入模型。
- 26,200 行中有一条完全重复的时间戳，去重后 26,199 行。`-9999` 替换为缺失（风速 1、最大 PAR 10、CO₂ 34）。输入仅向前填充，绝不使用未来插值；缺失目标直接排除。
- 存在一处 100 分钟间隔，跨越此处的 12 个窗口剔除；每个窗口和目标必须构成连续 13 个十分钟时间点。最终 26,141 个样本。
- 按去重后原始行的 70%/15%/15% 边界（18,339、22,269）划分，以目标时间归属分区，样本数为训练 18,293、验证 3,918、测试 3,930。标准化只拟合训练区前 18,339 行。
- 验证和测试首个窗口允许读取边界之前已观测的历史。测试为滚动单步预测，每次使用当时可获得的真实历史观测；不是从测试起点递归预测整个月。窗口有自然重叠，随机切分不适用。
- 岭回归、直方图梯度提升树（HGB）、GRU 均预测相对最后观测 CO₂ 的增量。所有模型使用同一划分。先根据验证 RMSE 选择超参数和模型，再计算测试指标，不使用测试集重新调参或重训。

## 实测结果

| 模型 | 验证 RMSE | 测试 MAE | 测试 RMSE | 测试 R² |
| --- | ---: | ---: | ---: | ---: |
| 持久性基线 | 2.9138 | 1.9507 | 3.5079 | 0.9781 |
| 岭回归 α=1 | 2.7640 | 1.9286 | 3.3996 | 0.9794 |
| HGB，15 叶节点（最终模型） | 2.6876 | 1.8271 | 3.3306 | 0.9803 |
| GRU，隐藏维度 32 | 2.6957 | 1.8778 | 3.3861 | 0.9796 |

误差单位 ppm。HGB 相对基线 RMSE 降低约 5.06%、MAE 降低约 6.34%。短期 CO₂ 自相关很强，基线已经较好，不应仅凭高 R² 夸大改进。验证集 HGB 与 GRU 差距很小；本实验是单次时间划分与单随机种子，不代表显著性结论。

训练集 CO₂ 绝对增量第 90 百分位为约 2.4 ppm；以此固定阈值划分测试误差：突变样本 928 个、RMSE 6.5831 ppm，其他 3,002 个、RMSE 1.0608 ppm。该分组使用真实目标，仅供事后诊断，不作为模型输入。测试末尾 7 月只有一个点，该月 R² 输出 `null`。

## 输出与报告集成

- `report.tex`、`references.bib`：可直接合并的小组报告章节及文献。
- `figures/forecast.png`、`figures/evaluation.png`：完整测试段与固定前 288 点预测曲线、模型比较与残差图。
- `outputs/data_audit.json`：数据指纹、缺失/重复/缺口检查、划分时间及样本数。
- `outputs/validation_search.csv`、`outputs/gru_history.csv`：全部候选验证结果、训练与早停记录。
- `outputs/metrics.json`、`outputs/error_analysis.json`：模型评估、突变分组与月份误差。
- `outputs/test_predictions.csv`、`outputs/val_predictions.csv`：逐时刻原始单位真值及各模型预测，可独立复算指标。
- `outputs/model.joblib`：最终 HGB、输入标准化器、特征顺序和窗口长度；推理时对已按时间清洗的 `(batch,12,21)` 输入标准化并展平，输出 `last_CO2 + model.predict(flat_input)`。只加载可信来源的 joblib 文件。
- `outputs/gru.pt`：验证最佳 GRU 权重及增量缩放因子。
- `task3-preview.tex`：任务三独立预览入口，不包含其他组员待完成章节。

根目录运行 `latexmk -pdf -outdir=build-course-report main.tex` 编译小组整份模板；只预览任务三则运行：

```powershell
latexmk -pdf -outdir=build-course-report tasks/task3-forecasting/task3-preview.tex
```

小组同步仓库：https://github.com/Morningliumengkun/data-mining-course-report-2026

## 验证记录（2026-12-16）

已完整重跑实验，逐列复算 CSV 的全部测试指标，加载最终模型复现预测，并通过未来数据扰动检查（训练窗口及训练标准化参数不变）。任务三独立 PDF 和小组主入口均使用 pdfLaTeX/BibTeX 编译成功，任务三无未定义引用或溢出版面，独立 PDF 两页已逐页检查。

任务三成品 PDF：`outputs/task3-report.pdf`。该文件仅包含任务三，供小组合并与审阅；小组整体报告仍需其他成员完善各自章节及公共信息。
