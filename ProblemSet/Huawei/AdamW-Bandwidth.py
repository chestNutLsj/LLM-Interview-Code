import sys


def bw_model_ver1():
    from math import sqrt

    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    idx = 1

    w1, w2, b = 0.0, 0.0, 0.0
    m_w1, m_w2, m_b = 0.0, 0.0, 0.0
    v_w1, v_w2, v_b = 0.0, 0.0, 0.0
    beta1, beta2 = 0.9, 0.999
    alpha, lam, eps = 0.001, 0.01, 1e-8

    beta1_t, beta2_t = 1.0, 1.0

    for t in range(1, n + 1):
        x1 = float(data[idx])
        x2 = float(data[idx + 1])
        y_true = float(data[idx + 2])
        idx += 3

        # 计算预测值和误差
        y_pred = w1 * x1 + w2 * x2 + b
        error = y_pred - y_true

        # 计算梯度
        grad_w1 = 2.0 * error * x1
        grad_w2 = 2.0 * error * x2
        grad_b = 2.0 * error

        # 更新动量
        m_w1 = beta1 * m_w1 + (1 - beta1) * grad_w1
        m_w2 = beta1 * m_w2 + (1 - beta1) * grad_w2
        m_b = beta1 * m_b + (1 - beta1) * grad_b
        v_w1 = beta2 * v_w1 + (1 - beta2) * (grad_w1**2)
        v_w2 = beta2 * v_w2 + (1 - beta2) * (grad_w2**2)
        v_b = beta2 * v_b + (1 - beta2) * (grad_b**2)

        # 计算偏差修正
        beta1_t *= beta1
        beta2_t *= beta2
        m_w1_hat = m_w1 / (1 - beta1_t)
        m_w2_hat = m_w2 / (1 - beta1_t)
        m_b_hat = m_b / (1 - beta1_t)
        v_w1_hat = v_w1 / (1 - beta2_t)
        v_w2_hat = v_w2 / (1 - beta2_t)
        v_b_hat = v_b / (1 - beta2_t)

        # 更新参数
        w1 -= alpha * (m_w1_hat / (sqrt(v_w1_hat) + eps) + lam * w1)
        w2 -= alpha * (m_w2_hat / (sqrt(v_w2_hat) + eps) + lam * w2)
        b -= alpha * (m_b_hat / (sqrt(v_b_hat) + eps) + lam * b)

    print(f"{w1:.6f} {w2:.6f} {b:.6f}")


def bw_model_ver2():
    """版本2：使用 PyTorch 自动求导和向量化编程"""
    import torch

    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    idx = 1

    # 初始化参数
    params = torch.zeros(3, dtype=torch.float64, requires_grad=True)  # w1, w2, b

    # AdamW 超参数
    alpha, lam, eps = 0.001, 0.01, 1e-8
    beta1, beta2 = 0.9, 0.999
    beta1_t, beta2_t = 1.0, 1.0

    # 记录动量和二阶矩
    m = torch.zeros_like(params)
    v = torch.zeros_like(params)

    for t in range(1, n + 1):
        x1 = float(data[idx])
        x2 = float(data[idx + 1])
        y_true = float(data[idx + 2])
        idx += 3

        # 特征向量
        x = torch.tensor([x1, x2, 1.0], dtype=torch.float64)  # 包含偏置项
        y_true = torch.tensor(y_true, dtype=torch.float64)

        # 前向计算 y_pred = w1*x1 + w2*x2 + b*1
        y_pred = torch.dot(params, x)
        loss = (y_pred - y_true) ** 2

        # 反向传播计算梯度
        loss.backward()

        # 获取梯度
        assert params.grad is not None, "梯度未计算，请检查反向传播是否正确执行"
        grad = params.grad.clone()

        # 梯度清零，为下一次迭代做准备
        params.grad.zero_()

        # 更新动量
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * (grad**2)

        # 计算偏差修正
        beta1_t *= beta1
        beta2_t *= beta2

        m_hat = m / (1 - beta1_t)
        v_hat = v / (1 - beta2_t)

        # 更新参数
        with torch.no_grad():
            params -= alpha * (m_hat / (torch.sqrt(v_hat) + eps) + lam * params)

    # 输出最终参数
    w1, w2, b = params.tolist()
    print(f"{w1:.6f} {w2:.6f} {b:.6f}")


def bw_model_ver3():
    """version 3: 使用 PyTorch 的 AdamW 优化器简化代码实现"""
    import torch
    from torch import optim

    data = sys.stdin.read().strip().split()
    if not data:
        return
    n = int(data[0])
    idx = 1

    # 初始化参数
    params = torch.zeros(3, dtype=torch.float64, requires_grad=True)  # w1, w2, b

    # 优化器
    optimizer = optim.AdamW(
        [params],
        lr=0.001,  # alpha
        weight_decay=0.01,  # lam
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    # 训练循环
    for _ in range(n):
        x1 = float(data[idx])
        x2 = float(data[idx + 1])
        y_true = float(data[idx + 2])
        idx += 3

        # 特征向量
        x = torch.tensor([x1, x2, 1.0], dtype=torch.float64)  # 包含偏置项
        y_true = torch.tensor(y_true, dtype=torch.float64)

        # 前向计算 y_pred = w1*x1 + w2*x2 + b*1
        y_pred = torch.dot(params, x)
        loss = (y_pred - y_true) ** 2

        # 反向传播和参数更新
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"{params[0]:.6f} {params[1]:.6f} {params[2]:.6f}")


if __name__ == "__main__":
    # bw_model_ver1()
    # bw_model_ver2()
    bw_model_ver3()
