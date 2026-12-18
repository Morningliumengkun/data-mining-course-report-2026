# 拓展任务二：企业财务问答 Agent 系统

本项目实现基于 DeepSeek Flash 的企业财务问答 Agent。
系统根据企业 CIK 和英文问题，自主选择财务指标匹配、
SQLite 数据库查询、企业年报检索及数值计算工具，
结合工具返回的证据生成回答。

项目采用课程提供的 FinanceQA 数据集，
通过训练集完成系统开发和方案选择，
固定方法后对测试集进行独立评测。

## 1. 实验结果

最终方案采用结构化年报检索、相邻片段筛选、
财务指标映射及有效年度数据过滤。

### 1.1 训练集对比实验

| 方法 | 支持题数 | 支持率 | 平均回答耗时/s | 平均工具调用次数 | 作答Token消耗 |
|---|---:|---:|---:|---:|---:|
| V1 Flat | 34/37 | 91.89% | 12.12 | 7.27 | 619471 |
| V2 Structured | 33/37 | 89.19% | 10.33 | 7.11 | 511965 |
| V3 Enhanced | 34/37 | 91.89% | 8.76 | 7.00 | 478145 |

相较于基础版本，最终方案在训练集支持率保持不变的情况下，
作答 Token 消耗降低 22.81%，总作答耗时降低 27.69%。

调用耗时和 Token 消耗仅统计作答阶段，
不包含索引准备和独立评分过程。

V1 首次评测时有一道题的检查器响应无法解析。
保留原始记录后，对未修改的预测结果进行了整批重评。
表中采用完整评测结果。

### 1.2 正式测试结果

| 企业 | 问题数 | 支持 | 矛盾 | 信息不足 | 支持率 |
|---|---:|---:|---:|---:|---:|
| Palantir | 10 | 10 | 0 | 0 | 100.00% |
| Abbott | 9 | 7 | 2 | 0 | 77.78% |
| 合计 | 19 | 17 | 2 | 0 | 89.47% |

- 总体支持率：89.47%
- 公司平均支持率：88.89%
- 总作答耗时：176.83 秒
- 平均回答耗时：9.31 秒
- 总工具调用次数：138
- 平均工具调用次数：7.26
- 作答 Token 总消耗：292388
- API 评分失败次数：0

支持率采用课程提供的独立检查器计算，
表示生成回答对参考答案的支持程度。

## 2. 系统架构

[Agent workflow](figures/01_agent_workflow.pdf)

系统提供以下四种工具。

| 工具 | 功能 |
|---|---|
| find_metrics | 根据自然语言查询匹配财务指标 |
| get_facts | 查询指定指标的历史财务数据 |
| search_filing | 检索目标企业的本地年报 |
| calculate | 计算增长率、比率及差值 |

大语言模型根据当前问题及已有工具结果，
自主决定下一步调用或结束作答。

每道题使用独立会话，最多执行 8 次工具调用。
单次年报检索最多返回 5 条证据。

## 3. 目录结构

```text
extension/
├── README.md
├── environment.yml
├── .env.example
├── .gitignore
├── ds.py
├── report.tex
├── references.bib
├── figures/
├── FinanceQA/
│   └── agent_workspace/
│       ├── agent.py
│       ├── tools_qa.py
│       ├── retrieval.py
│       ├── run.py
│       ├── offline.py
│       ├── test_flow.py
│       └── evaluate_run.py
└── results/
```

## 4. 实验环境

| 项目 | 配置 |
|---|---|
| 操作系统 | Windows |
| Python | 3.13.12 |
| SQLite | 3.51.1 |
| BeautifulSoup | 4.13.4 |
| 作答模型 | deepseek-flash |
| 评测模型 | deepseek-flash |
| 检索方法 | SQLite FTS5 + BM25 |
| 文本片段目标长度 | 1100 字符 |
| 最大工具调用次数 | 8 |
| 单次检索结果上限 | 5 |

本地负责数据处理、索引构建、工具执行和结果保存。
大语言模型推理由远程 API 服务完成，
无需在本地配置 CUDA 或 GPU。

## 5. 环境安装

在仓库根目录执行：

```powershell
Set-Location tasks/extension
conda env create -f environment.yml
conda activate finance_qa
```

也可以自行创建 Python 3.13 环境并安装依赖：

```powershell
python -m pip install beautifulsoup4==4.13.4
```

Python 自带的 SQLite 需要支持 FTS5。

可通过以下命令检查：

```powershell
python -c "import sqlite3; print(sqlite3.sqlite_version); sqlite3.connect(':memory:').execute('CREATE VIRTUAL TABLE docs USING fts5(body)'); print('FTS5 available')"
```

后续命令均在 tasks/extension 目录执行。

## 6. 数据准备

从课程提供的数据源获取 FinanceQA.zip。

将压缩包放入 tasks/extension 目录，
执行以下命令：

```powershell
python -m zipfile --metadata-encoding utf-8 -e FinanceQA.zip .
```

压缩包自身包含 FinanceQA 顶层目录。

解压后的主要目录如下：

```text
FinanceQA/
├── agent_workspace/
│   ├── data/
│   │   ├── finance.db
│   │   └── filings/
│   ├── train/
│   ├── test/
│   ├── contracts/
│   ├── prompts/
│   └── 自建Python程序
└── evaluation_only/
    └── evaluate.py
```

数据集包含6家企业、9份HTML年报和56道问题。

| 数据划分 | 企业数 | 问题数 |
|---|---:|---:|
| Train | 4 | 37 |
| Test | 2 | 19 |

课程原始数据及官方评测程序由课程压缩包提供，
使用前请按上述步骤准备。

## 7. API 配置

本实验使用 DeepSeek 官方 API。

申请地址：

https://platform.deepseek.com/

复制配置示例：

```powershell
Copy-Item .env.example .env
```

在 .env 文件中配置：

```text
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-flash
LLM_API_KEY=
```

可以通过密钥输入窗口临时提供 API Key，
也可以自行配置 DEEPSEEK_API_KEY 环境变量。

请勿将含真实密钥的 .env 提交至代码仓库。

真实作答和模型评分会调用外部 API，
并可能产生使用费用。

## 8. 离线验证

运行工具及集成测试：

```powershell
python FinanceQA/agent_workspace/test_flow.py -v
```

运行增强版本的离线模拟实验：

```powershell
python FinanceQA/agent_workspace/run.py --offline --mode enhanced
```

检查输出格式：

```powershell
python FinanceQA/agent_workspace/evaluate_run.py
```

离线模式调用真实数据库、年报检索和计算工具，
使用模拟模型完成交互。

离线结果仅用于程序验证，不产生真实支持率。

## 9. 真实模型实验

ds.py 封装作答、格式检查和独立评分流程。

### 9.1 三题预实验

```powershell
python ds.py pilot --key-dialog
```

### 9.2 基础方法

```powershell
python ds.py flat --key-dialog
```

### 9.3 结构化检索方法

```powershell
python ds.py structured --key-dialog
```

### 9.4 最终优化方法

```powershell
python ds.py enhanced --key-dialog
```

上述三组完整实验均使用全部37道训练题。

### 9.5 正式测试

本项目提交的首次正式测试结果已经保存。

在独立复现环境中固定方法后，
使用以下命令运行最终方案：

```powershell
python ds.py test enhanced --key-dialog
```

正式测试一次完成全部19道测试题，
保存整批预测结果后进行独立评分。

脚本检测到已有正式测试目录时，
会阻止重复执行正式作答。

### 9.6 已保存预测重新评分

若独立评测因接口异常而未完成，
可对原预测重新评分：

```powershell
python ds.py score <运行目录名> --key-dialog
```

请将 <运行目录名> 替换成实际运行目录名称。

## 10. 方法说明

### 10.1 V1：Flat

- HTML年报清洗。
- 固定长度文本切分。
- SQLite FTS5全文索引。
- BM25相关性排序。
- 财务查询及数值计算。

### 10.2 V2：Structured

在V1基础上增加：

- 年报Item章节识别。
- 章节条件检索。
- 表格行及表头上下文保留。
- 保留年份和计量单位信息。

### 10.3 V3：Enhanced

在V2基础上增加：

- 同企业、同年报、同章节相邻片段筛选。
- 基于查询词覆盖度的第五检索结果更新。
- 递延收入、合同负债等财务指标映射。
- 无有效年度数据的候选指标过滤。

相邻片段筛选保持最多5个检索结果的限制。

所有版本使用相同的模型、工具调用预算、
系统提示词和独立评分配置。

## 11. 结果保存

程序运行后会自动创建：

```text
FinanceQA/agent_workspace/artifacts/
FinanceQA/agent_workspace/outputs/
FinanceQA/evaluation_outputs/
```

其中：

- artifacts：派生的全文检索索引。
- outputs：各次作答结果。
- evaluation_outputs：格式检查及评分报告。

每次作答保存：

```text
config.json
predictions.json
tools.jsonl
```

各文件分别记录实验配置、生成回答和实际工具调用。

独立评测保存：

```text
check_时间戳.json
score_时间戳.json
```

历史实验材料按照运行名称整理在 results 目录。

详见 [实验记录说明](results/README.md)。

## 12. 实验图片

- [Agent系统架构](figures/01_agent_workflow.pdf)
- [相邻片段检索实例](figures/02_neighbor_evidence.pdf)
- [训练集逐题开销比较](figures/03_train_comparison.pdf)
- [测试集工具调用记录](figures/04_test_tools.pdf)

## 13. 实验说明

训练集用于开发、错误分析与方案选择。
模型参数未经额外训练。

最终采用V3完成正式测试。
测试集参考答案与评分反馈未用于方法设计或优化。

由于模型服务、推理配置和网络状态可能发生变化，
重新运行时的回答、评分、Token消耗及运行时间
可能与已保存结果存在差异。
