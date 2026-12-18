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

## 初版实测结果

| 模型 | 验证 RMSE | 测试 MAE | 测试 RMSE | 测试 R² |
| --- | ---: | ---: | ---: | ---: |
| 持久性基线 | 2.9138 | 1.9507 | 3.5079 | 0.9781 |
| 岭回归 α=1 | 2.7640 | 1.9286 | 3.3996 | 0.9794 |
| HGB，15 叶节点（初版） | 2.6876 | 1.8271 | 3.3306 | 0.9803 |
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
- `outputs/model.joblib`：初版 HGB、输入标准化器、特征顺序和窗口长度；推理时对已按时间清洗的 `(batch,12,21)` 输入标准化并展平，输出 `last_CO2 + model.predict(flat_input)`。只加载可信来源的 joblib 文件。
- `outputs/gru.pt`：验证最佳 GRU 权重及增量缩放因子。
- `task3-preview.tex`：任务三独立预览入口，不包含其他组员待完成章节。

根目录运行 `latexmk -pdf -outdir=build-course-report main.tex` 编译小组整份模板；只预览任务三则运行：

```powershell
latexmk -pdf -outdir=build-course-report tasks/task3-forecasting/task3-preview.tex
```

小组同步仓库：https://github.com/Morningliumengkun/data-mining-course-report-2026

## 验证记录（2026-12-16）

已完整重跑实验，逐列复算 CSV 的全部测试指标，加载最终模型复现预测，并通过未来数据扰动检查（训练窗口及训练标准化参数不变）。任务三独立 PDF 和小组主入口均使用 pdfLaTeX/BibTeX 编译成功，任务三无未定义引用或溢出版面，初版独立 PDF 两页已逐页检查。

任务三成品 PDF：`outputs/task3-report.pdf`。该文件仅包含任务三，供小组合并与审阅；小组整体报告仍需其他成员完善各自章节及公共信息。

## 围绕评分项的改进实验（当前最终版本）

新增 `improve.py` 和 `verify.py`，保留初版全部结果，新增结果单独保存在 `outputs/improved/`。

```powershell
python tasks/task3-forecasting/improve.py --data "D:/2026work/DataMining/DM_2026_Dataset/weather.csv"
python tasks/task3-forecasting/verify.py --data "D:/2026work/DataMining/DM_2026_Dataset/weather.csv"
```

改进脚本独立可运行，初版 `train.py` 用于重现原始比较。完整重现顺序为 `train.py` → `improve.py` → `verify.py` → 编译报告。

| 评分项 | 补强内容与证据 |
| --- | --- |
| 3.0 形式化描述，5 分 | 明确窗口维度、预测步长、增量预测公式与滚动单步评估条件 |
| 3.1 预处理及划分，5 分 | 数据指纹、缺测/重复/缺口审计；每折仅用历史训练数据拟合标准化；未来扰动检查 |
| 3.2 模型及设计，10 分 | 四类原始模型；窗口/变量/增量/派生特征消融；固定候选列表和可复现参数 |
| 3.3 效果评估，5 分 | 三折时序验证、逐点预测、突变/普通段对比、配对按日块自助区间、失败配置与局限分析 |

这些是对公开评分项的覆盖，不代表教师的实际评分承诺。

### 验证协议与特征

递增训练区/验证区为原始去重行的 0–45%/45–60%、0–60%/60–70%、0–70%/70–85%，三折有效训练样本分别 11,743、15,673、18,293，验证样本 3,930、2,620、3,918，总计 **10,468 个不重复折外预测**。每折重新拟合标准化参数，以合并折外平方误差后的 RMSE 选择配置。最终仍只使用原 70% 训练区拟合。

402 维派生特征包括原始窗口 252 维、每项指标最近一步差分/三步差分/均值/标准差/极差/斜率共 126 维，以及 12 个风向角的正余弦 24 维。全部由同一 12×21 历史窗口推导，无额外历史或日期输入。

预先列出 10 个配置，结果见 `rolling_summary.csv` 和 `rolling_folds.csv`。汇总验证 RMSE：原窗口增量 HGB **2.3987**，直接预测浓度 **2.7601**，仅 CO₂ **2.5086**，仅最后一点全部指标 **2.4469**；最终派生特征 15 叶 HGB **2.3741 ppm**。增加树数量及突变加权的汇总验证结果均未超过最终配置。最终配置并非每折最优。

### 当前最终结果

| 模型 | 原验证段 RMSE | 测试 MAE | 测试 RMSE | 测试 R² |
| --- | ---: | ---: | ---: | ---: |
| 持久性基线 | 2.9138 | 1.9507 | 3.5079 | 0.9781 |
| 初版 HGB | 2.6876 | 1.8271 | 3.3306 | 0.9803 |
| **派生特征 HGB（当前最终）** | **2.6288** | **1.8296** | **3.3159** | **0.9804** |

单位 ppm。新模型相对基线 RMSE 降低 **5.47%**，MAE 降低 **6.21%**；相对初版 HGB，RMSE 改善约 **0.44%**，MAE 略差约 **0.14%**。配置依据滚动验证 RMSE 选择，并非按测试集的多个指标择优。

按日配对块自助抽样（29 日块、2,000 次、种子 2026），新模型减去基线的 RMSE 差为 -0.1920 ppm，描述性 95% 百分位区间 [-0.2581, -0.1170] ppm。此区间仅反映当前测试段条件下的波动。初版测试结果已被查看，本次是后续改进比较，不能称为全新独立测试确认。

突变组新模型 RMSE **6.5628**、基线 **7.0174**；普通组新模型 **1.0392**、基线 **0.9418** ppm。总体收益主要来自降低突变大误差，普通时段仍可能多引入噪声，不能称所有情形全面改善。

### 新增文件与推理

- `outputs/improved/protocol.json`：拟合前写出的候选和选择规则。
- `rolling_folds.csv`、`rolling_summary.csv`、`rolling_predictions.csv`：30 个折/配置结果、汇总消融和全部折外预测。
- `selection.json`、`metrics.json`：冻结选择、测试指标、突变分组、自助区间。
- `model.joblib`：当前最终模型、标准化器、特征顺序和配置。
- `val_predictions.csv`、`test_predictions.csv`：当前最终模型逐点预测。
- `figures/rolling_ablation.png`、`figures/improved_forecast.png`：滚动消融与新模型预测。

当前最终模型推理：从可信文件加载 `outputs/improved/model.joblib`，对按时间清洗并前向填充的 `(batch,12,21)` 原始窗口用保存的 scaler 标准化，再调用 `improve.design(x_scaled, scaler, features, config['features'])`，输出 `last_CO2 + model.predict(designed_features)`。原始最后 CO₂ 单位为 ppm。`verify.py` 已实际加载模型并核验该流程。

报告正文和 `outputs/task3-report.pdf` 已更新，保留初版与改进版对比。小组主入口已接入正文，无需修改其他成员章节。

本次改进验证：`verify.py` 已通过保存模型推理复现、初版/新版/滚动验证指标复算、选择规则一致性、时间顺序及未来扰动隔离检查。更新后的任务三 PDF 为三页，已逐页检查；独立入口和小组主入口均编译通过，任务三无溢出版面或未定义引用。


报告更新：正文已调整为面向课程评阅的实验叙述，统一分支为 `task3-task4-report`。模型配置及实验输出保持不变，成品 PDF 已重新编译检查。
