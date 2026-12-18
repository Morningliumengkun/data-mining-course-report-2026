# 任务四：正常样本建模与无监督疾病判断

已完成评分项 4.0–4.3：形式化描述（5 分）、数据特点及方法理由（5 分）、预处理/模型/阈值实现（10 分）、测试评估与分析（5 分）。本目录只负责任务四；正文已由根目录 main.tex 引入。

## 运行与环境

在仓库根目录运行，Python 3.10+，CPU 即可：

```powershell
python -m venv tasks/task4-thyroid/.venv
tasks/task4-thyroid/.venv/Scripts/python -m pip install -r tasks/task4-thyroid/requirements.txt
tasks/task4-thyroid/.venv/Scripts/python tasks/task4-thyroid/train.py --data "D:/2026work/DataMining/DM_2026_Dataset/thyroid.zip"
tasks/task4-thyroid/.venv/Scripts/python tasks/task4-thyroid/verify.py --data "D:/2026work/DataMining/DM_2026_Dataset/thyroid.zip"
```

macOS/Linux 使用虚拟环境的 `bin/python`。参数也接受解压后含 train-set.csv、test-set.csv 的目录，或其上一级目录。数据不上传仓库；指纹见 outputs/data_audit.json。实测 Python 3.12.2、NumPy 1.26.4、pandas 2.3.3、scikit-learn 1.8.0、SciPy 1.16.3，完整环境记录见 outputs/environment.json。兼容依赖范围见 requirements.txt，不同依赖版本可能有微小差异。

## 协议及方法

- 老师给定训练 1,839 条，全部正常、无标签；测试 1,933 条，六维特征和 label，1 为患病。无监督/单类模型从正常样本学习，不训练有监督疾病分类器。
- 正常训练集按种子 42 分为拟合 1,471 条、校准 368 条。StandardScaler 仅拟合前一部分；所有模型与阈值校准均不使用测试数据。
- 预先确定主模型为多尺度 KNN：标准化空间第 5、20、50 近邻距离的几何平均，较大表示更异常。此设计结合局部与较大邻域，不假设正常数据严格高斯。候选及主设置在读取测试文件前保存到 protocol.json，模型校准保存后才读取测试特征与标签。
- 保守处理并列分数的正常校准 p 值为 `(1 + count(cal_score >= score))/(m+1)`，主阈值固定 `p <= 0.05`。分数阈值 2.2731579423，判定时严格大于该分数。p 值不是患病概率。
- 主设置意在兼顾筛查召回与误报，不利用测试标签挑选阈值；额外固定展示 alpha=0.01/0.025/0.05/0.10。保形边际误报控制依赖可交换等假设，不是有限测试集的绝对保证。
- 对照：单尺度 KNN、RobustScaler KNN、LOF、Isolation Forest、One-Class SVM、收缩 Mahalanobis、三成分 GMM、边缘经验尾部分数。全部使用同一拟合/校准划分，统一校准原则。测试结果不用于更换主模型。

## 实测结果

测试正常 1,839、患病 94，患病比例仅 4.86%。主模型：

| 指标 | 数值 |
| --- | ---: |
| ROC-AUC | 0.9777 |
| AP（平均精确率） | 0.8106 |
| 精确率 | 0.4660 |
| 召回率 | 0.9468 |
| F1 | 0.6246 |
| 特异度 | 0.9445 |
| 平衡准确率 | 0.9457 |
| TP / FN / FP / TN | 89 / 5 / 102 / 1737 |

检出 89/94 个疾病样本，漏判 5 条；191 个预警中 102 条误报，说明高 AUC 不等于高预警可靠性。全部判为正常已有 95.14% 普通准确率，因此主要报告 AUC、AP、召回、特异度及 F1，避免被不平衡比例误导。

| alpha | 精确率 | 召回率 | F1 | FP / FN |
| --- | ---: | ---: | ---: | ---: |
| 0.010 | 0.6529 | 0.8404 | 0.7349 | 42 / 15 |
| 0.025 | 0.6045 | 0.8617 | 0.7105 | 53 / 13 |
| 0.050（主设置） | 0.4660 | 0.9468 | 0.6246 | 102 / 5 |
| 0.100 | 0.3182 | 0.9681 | 0.4789 | 195 / 3 |

严格阈值的 F1 更高但漏判更多，不在看到测试结果后将其宣称为验证最优阈值。对照中边缘尾部分数 AUC=0.9818、AP=0.8671、召回=0.9681、F1=0.5948；说明尾部信号强，但并非所有固定阈值指标都更好。完整九模型比较见 model_comparison.csv。

种子 42/7/2026 的 AUC 为 0.9777/0.9780/0.9779，F1 为 0.6246/0.6798/0.5263。排序稳定，但校准阈值对样本划分较敏感，不能只展示最优种子。测试分层自助抽样 1,000 次，AUC 描述性 95% 区间 [0.9570,0.9914]、AP [0.7424,0.8793]，其范围不包含训练/校准不确定性。

## 数据审计、误判与局限

正常训练第二维有显著右偏，特征相关，标准差不一致；因此比较局部距离、隔离、全局协方差与密度模型。训练有 57 条重复特征；测试有 23 条重复特征，并有 56 条正常测试特征与训练完全一致。保留教师划分，不假设特征相同就是同一患者。患者 ID 缺失，不能保证患者级独立或把校准控制视为无条件保证。

固定主模型和阈值后，排除上述 56 条测试重合记录，余 1,877 条（94 条疾病），AUC=0.9770、AP=0.8106，召回及 F1 不变。数据重合不足以解释主要结果，但仍是泛化局限。漏判组分数低于阈值，部分患病样本接近正常支持区域；误报组属于正常稀疏长尾。六维已脱敏，不臆测指标医学名称。

## 输出与报告

- report.tex、references.bib：已接入小组主入口的正文及文献。
- task4-preview.tex、outputs/task4-report.pdf：任务四独立报告源和成品 PDF。
- figures/normal_features.png、ranking.png、decisions.png：数据分布、ROC/PR、混淆矩阵及阈值权衡。
- outputs/protocol.json：主模型、全部配置、拟合/校准行号、预设 alpha 和重复种子。
- data_audit.json、train_statistics.csv、train_correlations.csv：数据指纹、质量检查、统计及相关性。
- models.joblib：全部拟合模型、校准分数和重复划分模型；只加载可信文件。
- calibration_scores.csv、test_predictions.csv：校准分数、全部模型测试分数/p 值/预测。
- metrics.json、model_comparison.csv、threshold_sensitivity.csv、split_stability.csv：评估、不确定性、对照及稳定性。
- error_cases.csv、error_group_medians.csv、overlap_sensitivity.json：逐行误判、分组诊断及去除训练重合记录后的评估。

预测新样本：加载 models.joblib，按 feature_1 至 feature_6 顺序输入六维原始特征，调用保存模型的 score，再用 conformal_p(score, calibration_scores) 并以 p <= 0.05 判异常。Scaler 已封装在 Detector 中，不要重复标准化。通过脚本使用此自定义类，或先将任务四目录加入 Python 搜索路径。

独立编译命令（从仓库根目录）：

```powershell
latexmk -pdf -outdir=build-course-report tasks/task4-thyroid/task4-preview.tex
```

完整小组报告：`latexmk -pdf -outdir=build-course-report main.tex`。其他任务与公共作者/分工信息由小组维护。

验证脚本已复算九模型分数、p 值、阈值及指标，检查拟合/校准分区、训练内标准化、标签独立性与并列值处理。

仓库：https://github.com/Morningliumengkun/data-mining-course-report-2026

验证记录（2026-12-17）：完整运行训练与验证脚本；全部九模型分数、p 值、预测及指标复算通过。任务四独立 PDF 共三页，已逐页检查；任务四与小组主报告均编译成功，任务四无溢出版面或未定义引用。原始数据未提交，输出、模型、代码与报告均随仓库保存。


报告更新：正文已调整为面向课程评阅的实验叙述，统一分支为 `task3-task4-report`。模型配置及实验输出保持不变，成品 PDF 已重新编译检查。
