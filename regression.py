import pandas as pd
from sklearn.model_selection import train_test_split

data = pd.read_csv("Folds5x2_pp.csv")

X = data[["AT", "V", "AP", "RH"]]
y = data["PE"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)
print("数据形状:", data.shape)
print("X_train:", X_train.shape, " X_test:", X_test.shape)
print("y_train:", y_train.shape, " y_test:", y_test.shape)
print(X_train.head())
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

print("\n截距 θ0 =", model.intercept_)
print("系数 θ1~θ4 =", model.coef_)
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MSE :", round(mse, 4))
print("RMSE:", round(rmse, 4))
print("MAE :", round(mae, 4))
print("R²  :", round(r2, 4))
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
    "Noto Sans CJK SC",
    "DejaVu Sans",
]  # 中文正常显示
plt.rcParams["axes.unicode_minus"] = False

plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred, s=12, alpha=0.5, label="测试集样本")
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--",
    lw=2,
    label="理想预测线 y=x",
)
plt.xlabel("真实 PE")
plt.ylabel("预测 PE")
plt.title("线性回归：测试集预测值 vs 真实值")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("prediction.png", dpi=130)
plt.close()
resid = y_test - y_pred  # 残差 = 真实值 - 预测值

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(resid, bins=50, color="#4c9f70", edgecolor="white")
ax.axvline(0, color="r", ls="--", lw=1.5)
ax.set_xlabel("残差 (真实值 - 预测值)")
ax.set_ylabel("样本数")
ax.set_title("测试集残差分布")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("residuals.png", dpi=130)
plt.close()
