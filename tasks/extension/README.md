# 拓展作业二 · FinanceQA 企业财务问答 Agent

输入公司 CIK 和英文问题，模型按需查询 SQLite 财务指标、检索本地年报、计算同比或利润率，再根据工具返回的证据作答。每题使用独立会话，最多执行 8 次工具调用。

## 目录说明

代码位于 [FinanceQA/agent_workspace/](FinanceQA/agent_workspace/)。以下表格中的 Python 文件均相对于该目录。

| 文件 | 用途 |
| --- | --- |
| [run.py](FinanceQA/agent_workspace/run.py) | 批量作答入口，选择题集和检索方式，保存预测及工具日志 |
| [agent.py](FinanceQA/agent_workspace/agent.py) | 系统提示词、模型接口和多轮工具调用 |
| [tools_qa.py](FinanceQA/agent_workspace/tools_qa.py) | 指标匹配、只读 SQL 查询、年报搜索和数值计算 |
| [retrieval.py](FinanceQA/agent_workspace/retrieval.py) | HTML 清洗、切分、SQLite FTS5 索引和 BM25 排序 |
| [offline.py](FinanceQA/agent_workspace/offline.py) | 模拟模型请求，离线验证工具调用和结果保存 |
| [test_flow.py](FinanceQA/agent_workspace/test_flow.py) | 财年去重、年报检索和本机 HTTP 多轮调用测试 |
| [evaluate_run.py](FinanceQA/agent_workspace/evaluate_run.py) | 在整批作答结束后单独调用课程评测脚本 |

本目录的 [environment.yml](environment.yml) 定义 Conda 环境，[.env.example](.env.example) 提供模型配置示例。原有的 `report.tex`、`references.bib` 和 `figures/` 属于课程报告，程序运行无需编译报告。

## 准备环境和数据

从报告仓库根目录执行以下 PowerShell 命令。已有 `finance_qa` 环境时跳过创建步骤。后续命令都在 `tasks/extension/` 执行。

```powershell
Set-Location tasks/extension
conda env create -f environment.yml
conda activate finance_qa
```

将课程提供的 `FinanceQA.zip` 放在当前目录，执行一次解压。压缩包自带顶层 `FinanceQA/`，直接解压到当前目录即可。

```powershell
python -m zipfile --metadata-encoding utf-8 -e FinanceQA.zip .
```

解压后，数据库应位于 `FinanceQA/agent_workspace/data/finance.db`，9 份年报位于 `data/filings/`，题目位于同一工作区的 `train/` 和 `test/`。官方评测入口为 `FinanceQA/evaluation_only/evaluate.py`。这些课程原始材料由压缩包提供，不随代码提交。

## 离线验证

```powershell
python FinanceQA/agent_workspace/test_flow.py
python FinanceQA/agent_workspace/run.py --offline
python FinanceQA/agent_workspace/evaluate_run.py
```

离线模式在 37 道训练题上使用模拟模型，实际调用数据库、检索和计算工具。预测带有 `[OFFLINE SMOKE]` 标记，仅用于联调。默认评测只检查格式，不调用模型，也不产生支持率。

## 接入模型与独立评测

复制 `.env.example` 为本目录下的 `.env`，填写 `LLM_BASE_URL`、`LLM_MODEL`、`LLM_API_KEY`。使用支持工具调用的 Chat Completions 服务，基础地址包含服务所需的版本路径，程序会追加 `/chat/completions`。

```powershell
python FinanceQA/agent_workspace/run.py --limit 3
python FinanceQA/agent_workspace/run.py --mode flat
python FinanceQA/agent_workspace/run.py --mode structured
```

`flat` 按固定长度切分年报。默认的 `structured` 保留章节和表格上下文。两者都按公司筛选，每次检索最多返回 5 条证据。首次运行自动构建索引，修改切分逻辑后可加 `--rebuild` 重建。

每次运行产生独立的 `FinanceQA/agent_workspace/outputs/<运行名>/`。其中 `predictions.json` 保存答案，`tools.jsonl` 记录逐题调用、参数、结果、耗时和模型用量，`config.json` 记录配置。索引缓存在工作区的 `artifacts/`。

评测默认选择最近的运行，也可以在脚本名后传入运行目录名来指定实验。以下第二条命令会向检查器发送问题、参考答案和预测，并可能产生 API 费用。

```powershell
python FinanceQA/agent_workspace/evaluate_run.py
python FinanceQA/agent_workspace/evaluate_run.py --judge
```

检查器默认沿用作答模型配置。单独配置时，在 `.env` 中填写 `JUDGE_BASE_URL`、`JUDGE_MODEL`、`JUDGE_API_KEY`。评测结果写入 `FinanceQA/evaluation_outputs/<运行名>/`。

只用 train 反馈调整方法。冻结代码、模型、提示词和索引后，使用 `python FinanceQA/agent_workspace/run.py --split test --mode structured` 一次完成 19 道测试题。若最终选择基础版，改用 `--mode flat`。整批保存后再独立评分，保留首次正式结果。
