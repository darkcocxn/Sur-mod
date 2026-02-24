# -*- coding: utf-8 -*-
"""
传统高斯过程回归 (GPR) 训练脚本
任务：单一输入(地震波) -> 单一输出(最大层间位移角)
适用场景：结构参数固定的情况下，快速预测不同地震波下的响应。

流程：
1. 读取 CSV (格式参考: image_path, txt_path, max_drift_ratio)
2. 加载 .txt 地震波数据 (维度: N x 3000)
3. 特征工程: PCA 降维 (3000 -> 30)
4. 训练 GPR 模型 (Sklearn)
5. 评估与可视化
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# ==========================================
# 1. 用户配置 (USER CONFIG)
# ==========================================
# 输入 CSV 路径 (请修改为你生成的实际 CSV 路径)
CSV_PATH = r"X:\pyproject\Sur-Mod\CSV\小波图-层间位移角ROOT__exhaust_one_config.csv"

# 地震波序列长度 (需与 OpenSees 分析步数一致)
SEQ_LEN = 3000

# GPR 训练样本上限 (GPR 计算复杂度高，建议 < 3000 条，否则极慢)
# 如果 CSV 里有 20000 条，脚本会自动随机采样 2000 条用于训练
MAX_TRAIN_SAMPLES = 2000

# PCA 降维后的维度 (将 3000 个点压缩为 30 个特征)
N_PCA_COMPONENTS = 30

# 随机种子
SEED = 42

# 中文绘图设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


# ==========================================
# 2. 数据加载函数
# ==========================================
def load_data(csv_path, target_len=3000):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"找不到 CSV 文件: {csv_path}")

    print(f"正在读取 CSV: {csv_path}")
    df = pd.read_csv(csv_path)

    # 检查必要列
    required_cols = ['txt_path', 'max_drift_ratio']
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"CSV 缺少必要列，需要: {required_cols}")

    # 如果数据量过大，先进行下采样以节省加载时间
    if len(df) > MAX_TRAIN_SAMPLES * 1.5:
        print(f"数据量 ({len(df)}) 较大，随机采样 {int(MAX_TRAIN_SAMPLES * 1.5)} 条进行处理...")
        df = df.sample(n=int(MAX_TRAIN_SAMPLES * 1.5), random_state=SEED)

    waves = []
    drifts = []
    valid_count = 0

    print("正在加载地震波 .txt 文件...")
    # 使用 tqdm 显示进度
    for _, row in tqdm(df.iterrows(), total=len(df)):
        txt_path = row['txt_path']
        drift = row['max_drift_ratio']

        # 尝试读取 txt
        if os.path.exists(txt_path):
            try:
                # 假设 txt 是单列数据
                wave = np.loadtxt(txt_path)

                # 统一长度处理 (截断或补零)
                if len(wave) >= target_len:
                    wave = wave[:target_len]
                else:
                    wave = np.pad(wave, (0, target_len - len(wave)), 'constant')

                waves.append(wave)
                drifts.append(drift)
                valid_count += 1
            except Exception as e:
                # print(f"读取失败: {txt_path}, 错误: {e}")
                pass
        else:
            # print(f"文件不存在: {txt_path}")
            pass

    print(f"成功加载 {valid_count} 条有效数据。")
    return np.array(waves), np.array(drifts)


# ==========================================
# 3. 主程序
# ==========================================
def main():
    # --- A. 数据准备 ---
    X_raw, y = load_data(CSV_PATH, target_len=SEQ_LEN)

    if len(X_raw) == 0:
        print("错误：没有加载到任何数据，请检查 CSV 路径和 txt 文件路径。")
        return

    # 划分训练集和测试集
    # 这里严格控制训练集大小，防止 GPR 内存溢出
    train_size = min(len(y) - 100, MAX_TRAIN_SAMPLES)
    if train_size < 10: train_size = int(len(y) * 0.8)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, train_size=train_size, random_state=SEED
    )

    print(f"\n数据集划分:")
    print(f"  训练集: {X_train_raw.shape} (用于拟合模型)")
    print(f"  测试集: {X_test_raw.shape} (用于评估精度)")

    # --- B. 特征工程 (PCA 降维) ---
    print(f"\n[1/3] 特征工程: PCA 降维 ({SEQ_LEN} -> {N_PCA_COMPONENTS})...")
    # 地震波是高维数据，必须降维才能送入 GPR
    pca = PCA(n_components=N_PCA_COMPONENTS)

    # 仅在训练集上拟合 PCA
    X_train_pca = pca.fit_transform(X_train_raw)
    X_test_pca = pca.transform(X_test_raw)

    print(f"  PCA 解释方差比例: {np.sum(pca.explained_variance_ratio_):.2%}")
    print(f"  降维后特征形状: {X_train_pca.shape}")

    # 数据标准化 (GPR 对数值尺度敏感，建议对 Y 也做标准化)
    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
    # X 通常 PCA 后已经中心化，但为了保险可以再 Scaler 一下
    scaler_x = StandardScaler()
    X_train_scaled = scaler_x.fit_transform(X_train_pca)
    X_test_scaled = scaler_x.transform(X_test_pca)

    # --- C. 模型训练 (GPR) ---
    print(f"\n[2/3] 模型训练: Gaussian Process Regressor...")

    # 定义核函数 (Kernel)
    # ConstantKernel: 调整整体幅值
    # RBF: 径向基函数，捕捉非线性关系 (Length Scale 决定了波形相似度的敏感性)
    # WhiteKernel: 处理噪声 (Aleatoric Uncertainty)
    kernel = C(1.0, (1e-3, 1e3)) * RBF(length_scale=10.0, length_scale_bounds=(1e-2, 1e3)) \
             + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-10, 1e+1))

    gpr = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=2,  # 尝试 2 次优化以跳出局部最优
        random_state=SEED
    )

    gpr.fit(X_train_scaled, y_train_scaled)
    print("  训练完成。")
    print(f"  优化后的核参数: {gpr.kernel_}")

    # --- D. 预测与评估 ---
    print(f"\n[3/3] 模型评估...")

    # 预测 (返回均值和标准差)
    y_pred_scaled, y_std_scaled = gpr.predict(X_test_scaled, return_std=True)

    # 反标准化还原到真实物理量纲
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
    # 标准差也要还原 (乘以缩放系数)
    y_std = y_std_scaled * scaler_y.scale_[0]

    # 计算指标
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("-" * 40)
    print(f"  RMSE (均方根误差): {rmse:.5f}")
    print(f"  MAE  (平均绝对误差): {mae:.5f}")
    print(f"  R2 Score (拟合优度): {r2:.5f}")
    print("-" * 40)

    # --- E. 结果可视化 ---

    # 图1: 真实值 vs 预测值 (Parity Plot)
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    # 画对角线
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label="理想预测 (y=x)")
    plt.scatter(y_test, y_pred, alpha=0.6, s=15, color='blue')
    plt.title(f"预测对比 (R2={r2:.3f})")
    plt.xlabel("真实值 (OpenSees)")
    plt.ylabel("预测值 (GPR)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 图2: 样本序列图 + 置信区间
    plt.subplot(1, 2, 2)
    # 为了清晰，随机选 50 个样本并排序
    subset_idx = np.argsort(y_test)
    if len(subset_idx) > 50:
        # 等间距取50个
        subset_idx = subset_idx[np.linspace(0, len(subset_idx) - 1, 50).astype(int)]

    y_sub_true = y_test[subset_idx]
    y_sub_pred = y_pred[subset_idx]
    y_sub_std = y_std[subset_idx]
    x_axis = range(len(subset_idx))

    plt.plot(x_axis, y_sub_true, 'k-o', label='真实值', markersize=4, alpha=0.7)
    plt.plot(x_axis, y_sub_pred, 'r--s', label='预测值', markersize=4, alpha=0.7)
    # 95% 置信区间 (1.96 sigma)
    plt.fill_between(x_axis, y_sub_pred - 1.96 * y_sub_std, y_sub_pred + 1.96 * y_sub_std,
                     color='red', alpha=0.15, label='95% 置信区间')

    plt.title("预测结果与不确定性 (抽样排序)")
    plt.xlabel("样本索引")
    plt.ylabel("层间位移角")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()