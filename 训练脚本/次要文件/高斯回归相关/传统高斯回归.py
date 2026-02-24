# -*- coding: utf-8 -*-
"""
传统高斯过程回归 (GPR) 实现多模态融合
方法：PCA降维 (序列) + 拼接 (标量) -> GaussianProcessRegressor
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


# ==========================================
# 1. 模拟数据生成 (替换为你自己的数据读取逻辑)
# ==========================================
def generate_dummy_data(n_samples=500):
    print(f"正在生成 {n_samples} 条模拟数据...")

    # 模拟输入1：3000个点的地震波序列
    # 生成随机波形 (正弦波 + 噪声)
    t = np.linspace(0, 10, 3000)
    X_seq = []
    for _ in range(n_samples):
        freq = np.random.uniform(1, 5)
        phase = np.random.uniform(0, 2 * np.pi)
        # 3000维的向量
        wave = np.sin(freq * t + phase) + np.random.normal(0, 0.1, 3000)
        X_seq.append(wave)
    X_seq = np.array(X_seq)  # Shape: (N, 3000)

    # 模拟输入2：3个物理常数
    # 例如：质量, 刚度, 高度
    X_scalar = np.random.rand(n_samples, 3) * 100  # Shape: (N, 3)

    # 模拟输出：一个目标值 y (受频率和标量影响)
    # y = mean(scalar) + freq * 10
    freqs = np.array([np.mean(w[:100]) for w in X_seq])  # 简化的伪关系
    y = np.mean(X_scalar, axis=1) + freqs * 10 + np.random.normal(0, 0.5, n_samples)

    return X_seq, X_scalar, y


# ==========================================
# 2. 传统机器学习流水线
# ==========================================
def main():
    # --- A. 数据准备 ---
    X_seq_raw, X_scalar_raw, y = generate_dummy_data(n_samples=500)

    # 划分训练集和测试集
    X_seq_train, X_seq_test, X_scal_train, X_scal_test, y_train, y_test = train_test_split(
        X_seq_raw, X_scalar_raw, y, test_size=0.2, random_state=42
    )

    print("\n>>> 步骤1: 特征工程 (PCA降维)")
    # 地震波有3000维，直接进GPR太慢且效果差
    # 使用PCA保留95%的解释方差，或者强制指定组件数(例如20-50)
    pca = PCA(n_components=30)  # 将3000维压缩到30维

    # 注意：PCA只能在训练集上拟合
    X_seq_train_pca = pca.fit_transform(X_seq_train)
    X_seq_test_pca = pca.transform(X_seq_test)

    print(f"   原始序列维度: {X_seq_train.shape[1]}")
    print(f"   PCA降维后维度: {X_seq_train_pca.shape[1]}")
    print(f"   保留的方差比例: {np.sum(pca.explained_variance_ratio_):.2%}")

    print("\n>>> 步骤2: 多模态融合 (拼接)")
    # 将 PCA后的序列特征 与 物理标量 拼接
    X_train = np.hstack([X_seq_train_pca, X_scal_train])
    X_test = np.hstack([X_seq_test_pca, X_scal_test])

    print(f"   拼接后总特征维度: {X_train.shape[1]} (30来自序列 + 3来自标量)")

    print("\n>>> 步骤3: 数据标准化 (Standardization)")
    # GPR 对特征尺度非常敏感，必须标准化
    scaler_X = StandardScaler()
    scaler_y = StandardScaler()  # GPR通常也建议对y标准化

    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
    # y_test 不需要标准化，我们预测完反标准化回去对比

    # --- B. 定义传统高斯过程模型 ---
    print("\n>>> 步骤4: 拟合高斯过程回归 (GPR)")

    # 定义核函数 (Kernel)
    # RBF (径向基) 负责捕捉非线性关系
    # WhiteKernel 负责处理噪声 (Noise), 相当于承认数据有误差
    kernel = C(1.0) * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1)

    gpr = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=5,  # 防止局部最优，多跑几次优化
        alpha=0.0,  # 噪声已由 WhiteKernel 处理
        random_state=42
    )

    # 训练 (拟合)
    gpr.fit(X_train_scaled, y_train_scaled)
    print("   模型拟合完成。")
    print(f"   优化后的核参数: {gpr.kernel_}")

    # --- C. 预测与评估 ---
    print("\n>>> 步骤5: 预测与不确定性分析")
    # 预测均值(mu) 和 标准差(sigma)
    y_pred_scaled, y_std_scaled = gpr.predict(X_test_scaled, return_std=True)

    # 反标准化回真实物理量纲
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
    # 标准差也要反缩放 (乘以y的方差)
    y_std = y_std_scaled * scaler_y.scale_[0]

    # 计算指标
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"   RMSE: {rmse:.4f}")
    print(f"   R2 Score: {r2:.4f}")

    # --- D. 可视化 ---
    plt.figure(figsize=(10, 5))

    # 排序方便画图
    idx = np.argsort(y_test)
    plt.plot(y_test[idx], 'k-', label='True Value')
    plt.plot(y_pred[idx], 'r--', label='GPR Prediction')

    # 画出 95% 置信区间 (1.96 * std)
    plt.fill_between(
        range(len(idx)),
        y_pred[idx] - 1.96 * y_std[idx],
        y_pred[idx] + 1.96 * y_std[idx],
        color='red', alpha=0.2, label='95% Confidence'
    )

    plt.title(f"Traditional GPR Result (PCA + Kernel)\nRMSE: {rmse:.4f}")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()