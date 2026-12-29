# 联合循环电厂发电功率回归

给定环境温度 AT、排气真空度 V、大气压 AP 和相对湿度 RH，用多元线性回归估计发电功率 PE。实验保留四个原始特征，先建立一个便于解释的基线。

<p>
<img width="54%" src="docs/prediction.png" alt="测试集真实值与预测值，红色虚线为理想情况">
<img width="44%" src="docs/residuals.png" alt="真实值减去预测值的残差分布">
</p>

## 复现

将自行取得的 Combined Cycle Power Plant 数据保存为仓库根目录下的 `Folds5x2_pp.csv`，表头为 `AT,V,AP,RH,PE`。仓库只包含程序和聚合图表。

```sh
python -m pip install -r requirements.txt
python regression.py
```

[训练脚本](regression.py) 用 `random_state=42` 随机保留 25% 的样本作测试。运行后生成 `prediction.png` 和 `residuals.png`，绘制中文标签需要系统中的中文字体。

| 测试指标 | 本地复跑 |
| --- | ---: |
| 平均绝对误差 | 3.5858 |
| 均方根误差 | 4.5367 |
| 决定系数 R² | 0.9292 |

左图中红线下方的点表示模型低估了功率，右图把这类误差记为正值。随机划分衡量的是相似样本上的拟合能力，若要研究未来时段的预测性能，还需按时间留出数据。
