# 无监督甲状腺异常检测

将 thyroid.zip 放在本目录，使用 Python 3.12。训练脚本直接读取压缩包，生成九个模型及评估结果。验证脚本使用本次生成的 outputs 核对分数、阈值、拟合与校准划分、测试标签独立性。

```powershell
python -m pip install -r requirements.txt
python train.py --data thyroid.zip
python verify.py --data thyroid.zip
```
