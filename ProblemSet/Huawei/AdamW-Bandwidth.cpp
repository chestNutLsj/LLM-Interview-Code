#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>

using namespace std;

// 初始化权重和偏置，带宽模型为 y_pred = w1*x1 + w2*x2 + b
double w1=0.0, w2=0.0, b=0.0;
// AdamW优化器的超参数
const double beta1=0.9, beta2=0.999, lambda=0.01,alpha=0.001,episilon=1e-8;
// AdamW优化器的动量和二阶矩变量
double m_w1=0.0, m_w2=0.0, m_b=0.0;
double v_w1=0.0, v_w2=0.0, v_b=0.0;
// 输入数据和训练过程中的变量
double y_pred,x1,x2,y_true,loss,grad_w1,grad_w2,grad_b;
// 用于计算偏差修正
double  beta1_t =1.0, beta2_t =1.0;

int n; // 样本数量

int main() {

    /* version 2: 向量化实现
    */
    constexpr int dim = 3; // w1, w2, b
    double w[dim] = {0.0, 0.0, 0.0}; // 权重和偏置
    double m[dim] = {0.0} , v[dim] = {0.0}; // AdamW 的一、二阶动量
    cin >> n;
    // 预分配输入变量，避免循环内反复构造
    double x[dim-1];

    for (int t=1; t<=n; t++){
        cin >> x[0] >> x[1] >> y_true;

        // 前向计算
        y_pred = w[0]*x[0] + w[1]*x[1] + w[2];
        double error = y_pred - y_true;

        // 计算梯度
        double grad[dim] = {2*error*x[0], 2*error*x[1], 2*error};

        // 更新 AdamW 的一、二阶动量
        for (int i=0; i<dim; i++){
            m[i] = beta1 * m[i] + (1 - beta1) * grad[i];
            v[i] = beta2 * v[i] + (1 - beta2) * grad[i] * grad[i];
        }
        // 偏置修正系数
        beta1_t *= beta1;
        beta2_t *= beta2;
        double bc1 = 1 - beta1_t, bc2 = 1 - beta2_t;

        // 更新权重和偏置
        for (int i=0; i<dim; i++){
            double m_hat = m[i] / bc1;
            double v_hat = v[i] / bc2;
            w[i] -= alpha * (m_hat / (sqrt(v_hat) + episilon) + lambda * w[i]);
        }
    }

    /* version 1: 朴素实现
    for (int t=1; t<=n; t++)
    {
        cin>>x1>>x2>>y_true;

        // 前向计算
        y_pred=w1*x1+w2*x2+b;

        // 计算损失和梯度
        loss = (y_true-y_pred)*(y_true-y_pred);
        grad_w1 = -2 * x1 * (y_true - y_pred);
        grad_w2 = -2 * x2 * (y_true - y_pred);
        grad_b = -2 * (y_true - y_pred);

        // 更新 AdamW 的一、二阶动量
        m_w1 = beta1 * m_w1 + (1 - beta1) * grad_w1;
        m_w2 = beta1 * m_w2 + (1 - beta1) * grad_w2;
        m_b = beta1 * m_b + (1 - beta1) * grad_b;
        v_w1 = beta2 * v_w1 + (1 - beta2) * grad_w1 * grad_w1;
        v_w2 = beta2 * v_w2 + (1 - beta2) * grad_w2 * grad_w2;
        v_b = beta2 * v_b + (1 - beta2) * grad_b * grad_b;

        // 计算偏置修正
        beta1_t *= beta1;
        beta2_t *= beta2;
        double m_w1_hat = m_w1 / (1 - beta1_t);
        double m_w2_hat = m_w2 / (1 - beta1_t);
        double m_b_hat = m_b / (1 - beta1_t);
        double v_w1_hat = v_w1 / (1 - beta2_t);
        double v_w2_hat = v_w2 / (1 - beta2_t);
        double v_b_hat = v_b / (1 - beta2_t);

        // 更新权重和偏置
        w1 -= alpha * (m_w1_hat / (sqrt(v_w1_hat) + episilon) + lambda * w1);
        w2 -= alpha * (m_w2_hat / (sqrt(v_w2_hat) + episilon) + lambda * w2);
        b -= alpha * (m_b_hat / (sqrt(v_b_hat) + episilon) + lambda * b);
    }
    */
    cout << fixed << setprecision(6) ;
    cout << w[0] << ", " << w[1] << ", " << w[2] << endl; // version 2 输出
    // cout << w1 << ", " << w2 << ", " << b << endl; //version 1 输出
    return 0;
}