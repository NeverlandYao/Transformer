import numpy as np
import matplotlib.pyplot as plt

# 1. 准备数据
# 生成一些随机数据，模拟 y = 2x + 1 的线性关系，并加入一些噪声
np.random.seed(42)
X = 2 * np.random.rand(100, 1)  # 100个样本，特征维度为1
y = 4 + 3 * X + np.random.randn(100, 1)  # 真实方程 y = 3x + 4 + noise

# 2. 定义模型参数
# 我们需要学习 w (权重) 和 b (偏置)
# 初始化 w 和 b 为随机值
w = np.random.randn(1)
b = np.random.randn(1)

# 学习率 (learning rate) - 控制每次参数更新的步长
learning_rate = 0.1
# 迭代次数
n_iterations = 1000

# 3. 梯度下降 (Gradient Descent)
losses = []

print(f"初始参数: w = {w[0]:.4f}, b = {b[0]:.4f}")

for iteration in range(n_iterations):
    # 前向传播 (Forward Pass): 计算预测值
    y_pred = w * X + b
    
    # 计算损失 (Loss): 均方误差 (MSE) = (1/N) * sum((y_pred - y)^2)
    m = len(X)
    loss = (1/m) * np.sum((y_pred - y)**2)
    losses.append(loss)
    
    # 计算梯度 (Gradients)
    # loss 对 w 的导数: (2/m) * sum((y_pred - y) * x)
    gradients_w = (2/m) * np.sum((y_pred - y) * X)
    # loss 对 b 的导数: (2/m) * sum(y_pred - y)
    gradients_b = (2/m) * np.sum(y_pred - y)
    
    # 更新参数 (Update Parameters)
    w = w - learning_rate * gradients_w
    b = b - learning_rate * gradients_b
    
    if iteration % 100 == 0:
        print(f"Iteration {iteration}: Loss = {loss:.4f}, w = {w[0]:.4f}, b = {b[0]:.4f}")

print(f"最终参数: w = {w[0]:.4f}, b = {b[0]:.4f}")
print(f"真实参数: w = 3.0000, b = 4.0000 (近似)")

# 4. 可视化结果
plt.figure(figsize=(10, 5))

# 绘制原始数据和拟合直线
plt.subplot(1, 2, 1)
plt.scatter(X, y, color='blue', label='Data')
plt.plot(X, w * X + b, color='red', label='Prediction')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Linear Regression Result')
plt.legend()

# 绘制损失下降曲线
plt.subplot(1, 2, 2)
plt.plot(losses)
plt.xlabel('Iteration')
plt.ylabel('Loss (MSE)')
plt.title('Gradient Descent Progress')

plt.tight_layout()
plt.savefig('linear_regression_result.png')
print("结果图已保存为 linear_regression_result.png")
