# -*- coding: utf-8 -*-
"""
长短期记忆神经网络 (LSTM) 训练脚本
任务：单一输入(地震波) -> 单一输出(最大层间位移角)

描述：
本脚本使用 LSTM (Long Short-Term Memory) 神经网络进行地震波响应预测。
LSTM 是一种特殊的循环神经网络 (RNN)，能够学习长期依赖关系，
非常适合处理时间序列数据，如地震波形。

主要特点：
1. LSTM 层可以捕捉地震波中的时序特征和长期依赖
2. 支持双向 LSTM (Bidirectional LSTM) 以捕获前后文信息
3. 使用 Dropout 防止过拟合
4. 支持 GPU 加速训练

版本：LSTM 深度学习版
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ==========================================
# 1. 用户配置 (USER CONFIG)
# ==========================================
# 输入 CSV 路径 (请修改为你生成的实际 CSV 路径)
CSV_PATH = r"X:\pyproject\Sur-Mod\CSV\小波图-层间位移角ROOT__exhaust_one_config.csv"

# 地震波序列长度 (需与 OpenSees 分析步数一致)
SEQ_LEN = 3000

# 下采样因子 (将 3000 点降采样为 SEQ_LEN // DOWNSAMPLE_FACTOR 点，减少计算量)
DOWNSAMPLE_FACTOR = 10  # 3000 -> 300

# 最大训练样本数
MAX_TRAIN_SAMPLES = 2000

# LSTM 超参数
HIDDEN_SIZE = 128       # LSTM 隐藏层大小
NUM_LAYERS = 2          # LSTM 层数
BIDIRECTIONAL = True    # 是否使用双向 LSTM
DROPOUT = 0.3           # Dropout 比例

# 训练超参数
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
NUM_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 15  # 早停耐心值

# 随机种子
SEED = 42

# 设备配置
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 中文绘图设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 设置随机种子
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==========================================
# 2. LSTM 模型定义
# ==========================================
class LSTMRegressor(nn.Module):
    """
    基于 LSTM 的回归模型
    
    结构：
    - LSTM 层：捕捉时序特征
    - 全连接层：将 LSTM 输出映射到单一预测值
    """
    
    def __init__(self, input_size=1, hidden_size=128, num_layers=2, 
                 bidirectional=True, dropout=0.3):
        super(LSTMRegressor, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        # LSTM 层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 全连接层
        lstm_output_size = hidden_size * self.num_directions
        self.fc = nn.Sequential(
            nn.Linear(lstm_output_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )
        
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入张量, shape = (batch_size, seq_len, input_size)
            
        Returns:
            output: 预测值, shape = (batch_size, 1)
        """
        # LSTM 前向传播
        # lstm_out: (batch_size, seq_len, hidden_size * num_directions)
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # 取最后一个时间步的输出
        # 对于双向 LSTM，拼接正向和反向的最后隐藏状态
        if self.bidirectional:
            # h_n: (num_layers * num_directions, batch_size, hidden_size)
            # 取最后一层的正向和反向隐藏状态
            h_forward = h_n[-2, :, :]  # 正向最后一层
            h_backward = h_n[-1, :, :]  # 反向最后一层
            hidden = torch.cat([h_forward, h_backward], dim=1)
        else:
            hidden = h_n[-1, :, :]
        
        # 全连接层
        output = self.fc(hidden)
        return output


# ==========================================
# 3. 分层采样工具
# ==========================================
def stratified_downsample_df(df: pd.DataFrame, y_col: str, target_n: int, 
                              n_bins: int = 10, seed: int = 42) -> pd.DataFrame:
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

    if len(sampled) > target_n:
        sampled = sampled.sample(n=target_n, random_state=seed)
    elif len(sampled) < target_n:
        remaining = df2.drop(index=sampled.index, errors='ignore')
        need = target_n - len(sampled)
        if len(remaining) > 0:
            sampled = pd.concat([sampled, remaining.sample(n=min(need, len(remaining)), 
                                                           random_state=seed)], axis=0)

    sampled = sampled.drop(columns=['_y_bin'], errors='ignore')
    sampled = sampled.sample(frac=1, random_state=seed)
    return sampled


# ==========================================
# 4. 数据加载函数
# ==========================================
def load_data(csv_path, target_len=3000, downsample_factor=10):
    """
    加载数据并进行预处理
    
    Args:
        csv_path: CSV 文件路径
        target_len: 目标序列长度
        downsample_factor: 下采样因子
        
    Returns:
        X: 特征矩阵 (样本数, 序列长度)
        y: 标签向量
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"找不到 CSV 文件: {csv_path}")

    print(f"正在读取 CSV: {csv_path}")
    df = pd.read_csv(csv_path)

    required_cols = ['txt_path', 'max_drift_ratio']
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"CSV 缺少必要列，需要: {required_cols}")

    # 数据量较大时，先按 y 分层采样
    if len(df) > MAX_TRAIN_SAMPLES * 1.5:
        target_n = int(MAX_TRAIN_SAMPLES * 1.5)
        print(f"数据量 ({len(df)}) 较大，分层采样 {target_n} 条进行处理...")
        df = stratified_downsample_df(df, y_col='max_drift_ratio', 
                                       target_n=target_n, n_bins=10, seed=SEED)

    waves, drifts = [], []
    valid_count = 0

    print("正在加载地震波 .txt 文件...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        txt_path = row['txt_path']
        drift = row['max_drift_ratio']

        if os.path.exists(txt_path):
            try:
                wave = np.loadtxt(txt_path)
                if len(wave) >= target_len:
                    wave = wave[:target_len]
                else:
                    wave = np.pad(wave, (0, target_len - len(wave)))

                # 下采样以减少序列长度
                if downsample_factor > 1:
                    wave = wave[::downsample_factor]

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
# 5. 训练函数
# ==========================================
def train_epoch(model, dataloader, criterion, optimizer, device):
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    
    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        
        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        total_loss += loss.item() * X_batch.size(0)
    
    return total_loss / len(dataloader.dataset)


def evaluate(model, dataloader, criterion, device):
    """评估模型"""
    model.eval()
    total_loss = 0
    predictions = []
    targets = []
    
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            total_loss += loss.item() * X_batch.size(0)
            
            predictions.extend(outputs.cpu().numpy().flatten())
            targets.extend(y_batch.cpu().numpy().flatten())
    
    avg_loss = total_loss / len(dataloader.dataset)
    return avg_loss, np.array(predictions), np.array(targets)


# ==========================================
# 6. 主训练流程
# ==========================================
def main():
    print(f"使用设备: {DEVICE}")
    
    # 加载数据
    X_raw, y = load_data(CSV_PATH, target_len=SEQ_LEN, downsample_factor=DOWNSAMPLE_FACTOR)

    if len(X_raw) == 0:
        print("错误：没有加载到任何数据，请检查 CSV 路径和 txt 文件路径。")
        return

    # 数据标准化
    print("\n[1/4] 数据预处理...")
    scaler_X = StandardScaler()
    X_scaled = scaler_X.fit_transform(X_raw)
    
    scaler_y = StandardScaler()
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

    # 分层划分训练/验证/测试集
    train_size = min(len(y) - 100, MAX_TRAIN_SAMPLES)
    train_size = max(2, min(train_size, len(y) - 1))

    stratify_bins = None
    try:
        q = int(min(10, np.unique(y).size))
        if q >= 2:
            stratify_bins = pd.qcut(pd.Series(y), q=q, duplicates='drop')
    except Exception:
        stratify_bins = None

    try:
        X_train, X_temp, y_train, y_temp = train_test_split(
            X_scaled, y_scaled, train_size=train_size, random_state=SEED, stratify=stratify_bins
        )
    except ValueError as e:
        print(f"警告：分层划分失败，回退到随机划分。原因: {e}")
        X_train, X_temp, y_train, y_temp = train_test_split(
            X_scaled, y_scaled, train_size=train_size, random_state=SEED
        )

    # 将剩余数据分为验证集和测试集
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=SEED
    )

    print(f"  训练集: {X_train.shape}")
    print(f"  验证集: {X_val.shape}")
    print(f"  测试集: {X_test.shape}")

    # 转换为 PyTorch 张量
    # LSTM 输入需要 shape: (batch_size, seq_len, input_size)
    X_train_tensor = torch.FloatTensor(X_train).unsqueeze(-1)  # (N, seq_len, 1)
    y_train_tensor = torch.FloatTensor(y_train).unsqueeze(-1)  # (N, 1)
    
    X_val_tensor = torch.FloatTensor(X_val).unsqueeze(-1)
    y_val_tensor = torch.FloatTensor(y_val).unsqueeze(-1)
    
    X_test_tensor = torch.FloatTensor(X_test).unsqueeze(-1)
    y_test_tensor = torch.FloatTensor(y_test).unsqueeze(-1)

    # 创建 DataLoader
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 创建模型
    print(f"\n[2/4] 构建 LSTM 模型...")
    model = LSTMRegressor(
        input_size=1,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        bidirectional=BIDIRECTIONAL,
        dropout=DROPOUT
    ).to(DEVICE)
    
    print(f"  模型结构:")
    print(f"    - LSTM 隐藏层大小: {HIDDEN_SIZE}")
    print(f"    - LSTM 层数: {NUM_LAYERS}")
    print(f"    - 双向 LSTM: {BIDIRECTIONAL}")
    print(f"    - Dropout: {DROPOUT}")
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"    - 总参数量: {total_params:,}")
    print(f"    - 可训练参数: {trainable_params:,}")

    # 定义损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    # 训练循环
    print(f"\n[3/4] 开始训练 (共 {NUM_EPOCHS} epochs)...")
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    
    train_losses = []
    val_losses = []

    for epoch in range(NUM_EPOCHS):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, _, _ = evaluate(model, val_loader, criterion, DEVICE)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{NUM_EPOCHS}: "
                  f"Train Loss = {train_loss:.6f}, Val Loss = {val_loss:.6f}")
        
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"\n  Early stopping at epoch {epoch+1}")
            break

    # 加载最佳模型
    model.load_state_dict(best_model_state)

    # 测试集评估
    print(f"\n[4/4] 模型评估...")
    test_loss, y_pred_scaled, y_test_scaled = evaluate(model, test_loader, criterion, DEVICE)
    
    # 反标准化
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    y_test_original = scaler_y.inverse_transform(y_test_scaled.reshape(-1, 1)).flatten()
    
    # 计算指标
    mse = mean_squared_error(y_test_original, y_pred)
    mae = mean_absolute_error(y_test_original, y_pred)
    r2 = r2_score(y_test_original, y_pred)

    print(f"  测试集结果:")
    print(f"    MSE = {mse:.6f}")
    print(f"    MAE = {mae:.6f}")
    print(f"    R²  = {r2:.4f}")

    # ==========================================
    # 可视化
    # ==========================================
    
    # 图1：训练/验证损失曲线
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='训练损失', alpha=0.8)
    plt.plot(val_losses, label='验证损失', alpha=0.8)
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('训练过程损失曲线')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 图2：真实值 vs 预测值散点图
    plt.subplot(1, 2, 2)
    plt.scatter(y_test_original, y_pred, alpha=0.6, edgecolor='k', linewidth=0.5)
    min_val = min(y_test_original.min(), y_pred.min())
    max_val = max(y_test_original.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想预测 (y=x)')
    plt.xlabel('真实值 (OpenSees)')
    plt.ylabel('预测值 (LSTM)')
    plt.title(f'预测对比 (R²={r2:.4f}, MSE={mse:.6f})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

    # 图3：预测误差分布
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    errors = y_pred - y_test_original
    plt.hist(errors, bins=30, edgecolor='black', alpha=0.7)
    plt.axvline(x=0, color='r', linestyle='--', linewidth=2)
    plt.xlabel('预测误差')
    plt.ylabel('频次')
    plt.title('预测误差分布')
    plt.grid(True, alpha=0.3)
    
    # 图4：按真实值排序的预测对比
    plt.subplot(1, 2, 2)
    idx = np.argsort(y_test_original)
    n_show = min(50, len(idx))
    sub_idx = idx[:n_show]
    
    x_axis = np.arange(n_show)
    plt.plot(x_axis, y_test_original[sub_idx], 'o-', label='真实值', markersize=4)
    plt.plot(x_axis, y_pred[sub_idx], 's-', label='预测值', markersize=4)
    plt.xlabel('样本索引 (按真实值排序)')
    plt.ylabel('层间位移角')
    plt.title('预测结果对比 (抽样)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

    print("\n训练完成！")


if __name__ == "__main__":
    main()
