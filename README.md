# 数据挖掘导论 · 多人协作报告模板

任务三已完成：数据清洗、时序划分、标准化与窗口构建、四类模型比较、逐点预测、误差分析及报告正文。复现实验和结果见[任务三运行说明](tasks/task3-forecasting/README.md)。改进版增加三折时间验证及设计消融；最终模型测试 MAE 为 1.8296 ppm，RMSE 为 3.3159 ppm，R² 为 0.9804，按汇总滚动验证 RMSE 选择。

任务四已完成：正常样本建模、校准阈值、九模型对照、误判/稳定性/数据重合分析及报告正文。主模型测试 AUC 0.9777、召回率 94.68%，运行与完整结果见[任务四说明](tasks/task4-thyroid/README.md)。

每位成员在自己的任务目录里写正文、放图片和维护文献。汇总人编辑 [main.tex](main.tex)，填写题目、作者、中英文摘要与关键词、引言、总结和小组分工表。编译一次主文件即可得到整份报告。

## 任务三与任务四统一分支

任务三、任务四的代码、实验输出、模型和润色后报告统一维护于 `task3-task4-report` 分支。两篇正文已按问题、数据处理、方法、实验结果与分析组织，分别接入 `main.tex`；独立成品位于各任务的 `outputs/task3-report.pdf` 和 `outputs/task4-report.pdf`。

## 找到自己负责的文件

| 任务 | 打开并编辑 |
| --- | --- |
| 任务一 · 图像无监督聚类 | [聚类正文](tasks/task1-clustering/report.tex) |
| 任务二 · 图像异常检测 | [异常检测正文](tasks/task2-image-anomaly/report.tex) |
| 任务三 · 时间序列预测 | [预测正文](tasks/task3-forecasting/report.tex) |
| 任务四 · 无监督疾病判断 | [疾病判断正文](tasks/task4-thyroid/report.tex) |
| 拓展 · 跨模态异常检测或企业财务问答 Agent | [拓展正文](tasks/extension/report.tex) |

把各小节的填写提示替换为自己的方法、实验结果与分析。拓展任务任选一个方向，将章节标题改为所选题目。五个文件都已接入主文件，保存后重新编译即可预览。

## 在本地编译

安装含中文支持的 TeX Live（本模板用到 pdfLaTeX、BibTeX 和 latexmk）。在本目录，即 `main.tex` 所在目录，打开终端运行：

```sh
latexmk -pdf -outdir=build-course-report main.tex
```

这条命令可在 Windows PowerShell、macOS 或 Linux 终端运行。编译完成后打开 `build-course-report/main.pdf`。使用编辑器时，选择 `main.tex` 为主文档，使用 latexmk 调用 pdfLaTeX。

## 在 Overleaf 上合写

1. 把本目录内的源文件与 `tasks/`、`bib/`、`styles/`、`fonts/` 一起打成 ZIP，确保 `main.tex` 和 `latexmkrc` 位于压缩包根目录。生成的 `build-course-report/` 可跳过。
2. 在 Overleaf 新建项目并上传 ZIP，主文档选择 `main.tex`，编译器选择 **pdfLaTeX**。
3. 邀请组员加入同一项目。每人编辑上表中分配给自己的文件，点击 **Recompile** 即可预览整份报告。

## 在自己的章节里插图和引用文献

- **图片**放在自己任务下的 `figures/` 文件夹，插图路径从 `main.tex` 所在目录写起。例如将聚类结果图命名为 `clusters.png` 后，使用 `\includegraphics[width=\linewidth]{tasks/task1-clustering/figures/clusters.png}`。
- **图表标签**加上任务前缀，例如在图题后写 `\label{fig:task1-clusters}`，在正文里用 `图~\ref{fig:task1-clusters}` 引用。
- **新增文献**写入本任务目录里的 `references.bib`，再用 `\cite{文献键}` 引用。每个条目使用全工程唯一的键；已有的共享条目可以直接引用。编译时各任务引用的文献会合并到文末。

字体、字号、页面布局和脚本用法见[课程报告模板使用说明](课程报告模板使用说明.md)。
