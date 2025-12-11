# 线性回归与梯度下降 (Linear Regression & Gradient Descent)

本文档总结了线性回归的基本原理以及如何使用梯度下降算法进行参数学习。配套代码见 `linear_regression.py`。

## 1. 核心概念

### 线性回归 (Linear Regression)
线性回归的目标是找到一条直线（在高维空间中是超平面）来拟合数据，以预测目标值。
模型公式：
$$ y = wx + b $$
其中：
- $w$ (Weight)：权重，决定直线的斜率。
- $b$ (Bias)：偏置，决定直线的截距。

### 损失函数 (Loss Function)
为了衡量模型的好坏，我们需要一个指标来计算预测值与真实值之间的差距。在线性回归中，通常使用 **均方误差 (Mean Squared Error, MSE)**。
$$ L(w, b) = \frac{1}{m} \sum_{i=1}^{m} (\hat{y}^{(i)} - y^{(i)})^2 $$
其中：
- $m$ 是样本数量。
- $\hat{y}^{(i)}$ 是第 $i$ 个样本的预测值。
- $y^{(i)}$ 是第 $i$ 个样本的真实值。

### 梯度下降 (Gradient Descent)
梯度下降是一种优化算法，用于最小化损失函数。可以将其想象为“下山”的过程：
1.  **梯度 (Gradient)**：损失函数在当前位置的坡度（导数）。梯度指向函数增长最快的方向，所以我们需要沿着梯度的**反方向**移动，以减小损失。
2.  **学习率 (Learning Rate, $\alpha$)**：控制每一步移动的步长。
    - 步长太小：收敛速度慢。
    - 步长太大：可能导致震荡甚至无法收敛。

## 2. 数学推导

为了使用梯度下降更新参数 $w$ 和 $b$，我们需要计算损失函数 $L$ 对它们的偏导数。

将预测公式 $\hat{y} = wx + b$ 代入损失函数：
$$ L(w, b) = \frac{1}{m} \sum_{i=1}^{m} (wx^{(i)} + b - y^{(i)})^2 $$

### 对 $w$ 的偏导数 (Gradient w.r.t $w$)
根据链式法则：
$$ \frac{\partial L}{\partial w} = \frac{2}{m} \sum_{i=1}^{m} (wx^{(i)} + b - y^{(i)}) \cdot x^{(i)} $$
$$ \frac{\partial L}{\partial w} = \frac{2}{m} \sum_{i=1}^{m} (\hat{y}^{(i)} - y^{(i)}) \cdot x^{(i)} $$

### 对 $b$ 的偏导数 (Gradient w.r.t $b$)
$$ \frac{\partial L}{\partial b} = \frac{2}{m} \sum_{i=1}^{m} (wx^{(i)} + b - y^{(i)}) $$
$$ \frac{\partial L}{\partial b} = \frac{2}{m} \sum_{i=1}^{m} (\hat{y}^{(i)} - y^{(i)}) $$

### 参数更新公式
$$ w \leftarrow w - \alpha \frac{\partial L}{\partial w} $$
$$ b \leftarrow b - \alpha \frac{\partial L}{\partial b} $$

## 3. 代码实现逻辑

在 `linear_regression.py` 中，我们手动实现了上述过程：

1.  **数据准备**：生成模拟数据 $y = 3x + 4 + \text{noise}$。
2.  **初始化**：随机初始化 $w$ 和 $b$。
3.  **迭代训练**：
    - **前向传播**：计算 `y_pred = w * X + b`。
    - **计算梯度**：根据上述公式计算 `gradients_w` 和 `gradients_b`。
    - **参数更新**：使用学习率更新 `w` 和 `b`。
4.  **可视化**：绘制拟合直线和 Loss 下降曲线（见 `linear_regression_result.png`）。

## 4. 关键代码片段

```python
# 梯度计算
gradients_w = (2/m) * np.sum((y_pred - y) * X)
gradients_b = (2/m) * np.sum(y_pred - y)

# 参数更新
w = w - learning_rate * gradients_w
b = b - learning_rate * gradients_b
```

## 5. 实验结果
运行脚本后，可以看到 Loss 随着迭代次数增加迅速下降，最终 $w$ 和 $b$ 会收敛到真实值（$3$ 和 $4$）附近。
