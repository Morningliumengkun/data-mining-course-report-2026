# 气象序列单步预测

使用 Python 3.12，将 weather.csv 放在当前目录。先运行基础模型，再用滚动验证选择改进方案，最后复核指标。

```powershell
python -m pip install -r requirements.txt
python train.py --data weather.csv
python improve.py --data weather.csv
python verify.py --data weather.csv
```

基础结果保存在 outputs，改进结果在 outputs/improved。验证脚本依赖前两个阶段生成的预测、模型及配置。历史实验使用 scikit-learn 1.8.0 和 PyTorch 2.10.0 CPU。
