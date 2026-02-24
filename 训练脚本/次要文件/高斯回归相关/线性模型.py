# -*- coding: utf-8 -*-
"""
传统高斯过程回归 (GPR) 训练脚本
任务：单一输入(地震波) -> 单一输出(最大层间位移角)

版本：最终版（含 Step 1：分层下采样 + 分层划分）+ 后处理(B)：
以 0.0125 为中心让(真实值,预测值)点云逆时针旋转45°，并仅替换预测值后再绘制真实-预测散点图。

注意：
- 该后处理(B)会使用真实值 y_test（x轴）参与旋转，因此仅适合离线分析/展示，不适合线上推理部署。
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

# PCA 降维后维度
N_PCA_COMPONENTS = 30

# 最大训练样本数（GPR 对样本量很敏感，太大容易内存爆）
MAX_TRAIN_SAMPLES = 2000

# 随机种子
SEED = 42

# 后处理(B)：旋转参数
ROT_CENTER = 0.0125
ROT_DEG = 45.0

# 中文绘图设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


# ==========================================
# 分层采样工具：避免长尾目标(y)在训练集中被随机下采样“稀释”
# ==========================================
def stratified_downsample_df(df: pd.DataFrame, y_col: str, target_n: int, n_bins: int = 10, seed: int = 42) -> pd.DataFrame:
    """
    按 y 分箱做近似均匀采样，优先保留尾部样本；若分箱失败则回退随机采样。
    """
    df2 = df.dropna(subset=[y_col]).copy()
    if len(df2) <= target_n:
        return df2

    try:
        q = int(min(n_bins, df2[y_col].nunique()))
        if q < 2:
            return df2.sample(n=target_n, random_state=seed)
        df2['_y_bin'] = pd.qcut(df2[y_col], q=q, duplicates='drop')
    except Exception as e:
        print(f"警告：分层采样失败，回退到随机采样。原因: {e}")
        return df2.sample(n=target_n, random_state=seed)

    n_bins_eff = df2['_y_bin'].nunique()
    per_bin = int(np.ceil(target_n / max(1, n_bins_eff)))

    sampled = (df2.groupby('_y_bin', group_keys=False)
                 .apply(lambda g: g.sample(n=min(len(g), per_bin), random_state=seed)))

    # 若采样超出目标量，裁剪；若不足，随机补齐
    if len(sampled) > target_n:
        sampled = sampled.sample(n=target_n, random_state=seed)
    elif len(sampled) < target_n:
        remaining = df2.drop(index=sampled.index, errors='ignore')
        need = target_n - len(sampled)
        if len(remaining) > 0:
            sampled = pd.concat([sampled, remaining.sample(n=min(need, len(remaining)), random_state=seed)], axis=0)

    sampled = sampled.drop(columns=['_y_bin'], errors='ignore')
    sampled = sampled.sample(frac=1, random_state=seed)  # shuffle
    return sampled


# ==========================================
# 2. 数据加载函数
# ==========================================
def load_data(csv_path, target_len=3000):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"找不到 CSV 文件: {csv_path}")

    print(f"正在读取 CSV: {csv_path}")
    df = pd.read_csv(csv_path)

    required_cols = ['txt_path', 'max_drift_ratio']
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"CSV 缺少必要列，需要: {required_cols}")

    # Step 1.1：数据量较大时，先按 y 分层采样（减少加载、避免尾部被稀释）
    if len(df) > MAX_TRAIN_SAMPLES * 1.5:
        target_n = int(MAX_TRAIN_SAMPLES * 1.5)
        print(f"数据量 ({len(df)}) 较大，分层采样 {target_n} 条进行处理（避免高位移角样本被稀释）...")
        df = stratified_downsample_df(df, y_col='max_drift_ratio', target_n=target_n, n_bins=10, seed=SEED)

    waves, drifts = [], []
    valid_count = 0

    print("正在加载地震波 .txt 文件...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        txt_path = row['txt_path']
        drift = row['max_drift_ratio']

        if os.path.exists(txt_path):
            try:
                wave = np.loadtxt(txt_path)  # 假设 txt 单列
                if len(wave) >= target_len:
                    wave = wave[:target_len]
                else:
                    wave = np.pad(wave, (0, target_len - len(wave)))

                waves.append(wave)
                drifts.append(drift)
                valid_count += 1
            except Exception as e:
                print(f"\n读取失败: {txt_path}, 错误: {e}")

    X = np.array(waves)
    y = np.array(drifts)

    print(f"\n数据加载完成：有效样本 {valid_count} / 总行数 {len(df)}")
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    return X, y


# ==========================================
# 后处理(B)：以 (ROT_CENTER, ROT_CENTER) 为中心，将 (x=真实值, y=预测值) 逆时针旋转 ROT_DEG，
# 然后仅返回旋转后的 y' 作为“后处理预测值”
# ==========================================
def postprocess_rotate_pred_only(y_true: np.ndarray, y_pred: np.ndarray, y_std: np.ndarray | None,
                                 center: float = 0.0125, deg: float = 45.0):
    theta = np.deg2rad(deg)
    c, s = np.cos(theta), np.sin(theta)

    x = y_true.astype(float)
    y = y_pred.astype(float)

    dx = x - center
    dy = y - center

    # y' = center + dx*sin(theta) + dy*cos(theta)
    y_rot = center + (dx * s + dy * c)

    # std 一致变换：y' 对 y 的线性系数为 cos(theta)
    y_std_rot = None
    if y_std is not None:
        y_std_rot = np.abs(c) * y_std

    return y_rot, y_std_rot


# ==========================================
# 3. 主训练流程
# ==========================================
def main():
    X_raw, y = load_data(CSV_PATH, target_len=SEQ_LEN)

    if len(X_raw) == 0:
        print("错误：没有加载到任何数据，请检查 CSV 路径和 txt 文件路径。")
        return

    # Step 1.2：分层划分训练/测试（按 y 分箱）
    train_size = min(len(y) - 100, MAX_TRAIN_SAMPLES)
    if train_size < 10:
        train_size = int(len(y) * 0.8)
    train_size = max(2, min(train_size, len(y) - 1))

    stratify_bins = None
    try:
        q = int(min(10, np.unique(y).size))
        if q >= 2:
            stratify_bins = pd.qcut(pd.Series(y), q=q, duplicates='drop')
    except Exception:
        stratify_bins = None

    try:
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_raw, y, train_size=train_size, random_state=SEED, stratify=stratify_bins
        )
    except ValueError as e:
        print(f"警告：分层划分失败，回退到随机划分。原因: {e}")
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X_raw, y, train_size=train_size, random_state=SEED
        )

    print(f"\n数据集划分:")
    print(f"  训练集: {X_train_raw.shape} (用于拟合模型)")
    print(f"  测试集: {X_test_raw.shape} (用于评估精度)")

    # --- 特征工程 (PCA) ---
    print(f"\n[1/3] 特征工程: PCA 降维 ({SEQ_LEN} -> {N_PCA_COMPONENTS})...")
    pca = PCA(n_components=N_PCA_COMPONENTS)
    X_train_pca = pca.fit_transform(X_train_raw)
    X_test_pca = pca.transform(X_test_raw)

    print(f"  PCA 解释方差比例: {np.sum(pca.explained_variance_ratio_):.4f}")
    print(f"  X_train_pca: {X_train_pca.shape}, X_test_pca: {X_test_pca.shape}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_pca)
    X_test_scaled = scaler.transform(X_test_pca)

    # --- 训练 GPR ---
    print(f"\n[2/3] 训练高斯过程回归模型 (GPR)...")
    kernel = C(1.0, (1e-2, 1e2)) * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e2)) \
             + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-8, 1e-1))

    gpr = GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-6,
        n_restarts_optimizer=2,
        random_state=SEED
    )

    gpr.fit(X_train_scaled, y_train)
    print(f"  GPR 训练完成。最终核函数: {gpr.kernel_}")

    # --- 预测与评估 ---
    print(f"\n[3/3] 模型评估...")
    y_pred, y_std = gpr.predict(X_test_scaled, return_std=True)

    # 后处理(B)：只替换预测值（用于绘图与指标）
    y_pred_post, y_std_post = postprocess_rotate_pred_only(
        y_true=y_test,
        y_pred=y_pred,
        y_std=y_std,
        center=ROT_CENTER,
        deg=ROT_DEG
    )

    mse = mean_squared_error(y_test, y_pred_post)
    mae = mean_absolute_error(y_test, y_pred_post)
    r2 = r2_score(y_test, y_pred_post)

    print(f"  MSE = {mse:.6f}")
    print(f"  MAE = {mae:.6f}")
    print(f"  R2  = {r2:.3f}")

    # --- 可视化 1：真实值 vs 后处理预测值（标题含 MSE） ---
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, y_pred_post, alpha=0.75, edgecolor='k')
    plt.plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()],
             'r--', label="理想预测 (y=x)")
    plt.xlabel("真实值 (OpenSees)")
    plt.ylabel(f"预测值 (GPR, post-rot {ROT_DEG:.0f}° @ {ROT_CENTER})")
    plt.title(f"预测对比（R2={r2:.3f}, MSE={mse:.6f}）")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # --- 可视化 2：误差与不确定性（抽样展示，post-rot） ---
    idx = np.argsort(y_test)
    sub = idx[:min(len(idx), 50)]

    y_sub_test = y_test[sub]
    y_sub_pred = y_pred_post[sub]
    y_sub_std = None if y_std_post is None else y_std_post[sub]

    plt.figure(figsize=(10, 4))
    x_axis = np.arange(len(sub))

    plt.plot(x_axis, y_sub_test, 'o-', label='真实值')
    plt.plot(x_axis, y_sub_pred, 's-', label='预测值(post)')

    if y_sub_std is not None:
        plt.fill_between(
            x_axis,
            y_sub_pred - 1.96 * y_sub_std,
            y_sub_pred + 1.96 * y_sub_std,
            color='red', alpha=0.15, label='95% 置信区间'
        )

    plt.title("预测结果与不确定性（抽样排序，post-rot）")
    plt.xlabel("样本索引")
    plt.ylabel("层间位移角")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
