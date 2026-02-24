import os
import re
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ==============================================================================
# 1. 超参数定义 (Hyperparameters) - 调试区
# ==============================================================================
CONFIG = {
    # 路径设置
    'data_dir': './seismic_data_txt',  # 请修改为您的TXT文件夹路径
    'model_save_path': 'best_lstm_model.pth',

    # 数据预处理参数
    'target_dt': 0.01,  # 统一重采样的时间步长 (秒)
    'total_duration': 30.0,  # 所有文件的总时长 (秒)
    'sequence_length': 50,  # 输入序列长度 (也就是看过去多少个点)
    'train_split_ratio': 0.8,  # 训练集占比

    # 训练参数
    'batch_size': 64,
    'input_size': 1,  # 输入特征维度 (只有振幅)
    'hidden_size': 128,  # LSTM 隐藏层单元数
    'num_layers': 2,  # LSTM 层数
    'output_size': 1,  # 输出维度 (预测下一个点)
    'learning_rate': 0.001,
    'num_epochs': 50,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'num_workers': 0  # Windows下建议设为0，Linux可设为2或4
}

print(f"Running on device: {CONFIG['device']}")


# ==============================================================================
# 2. 数据处理工具函数
# ==============================================================================

def parse_dt_from_filename(filename):
    """
    从文件名中提取时间步长 DT。
    示例: RSN164_IMPVALL.H_H-CPE237_DT_0.0100 -> 返回 0.0100
    """
    # 正则表达式匹配 _DT_ 后面的数字
    match = re.search(r'DT_([\d\.]+)', filename)
    if match:
        return float(match.group(1))
    else:
        raise ValueError(f"无法从文件名中解析 DT: {filename}")


def load_and_resample_file(filepath, original_dt, target_dt, duration):
    """
    读取TXT，重采样到统一的时间步长，并进行归一化。
    """
    try:
        # 假设TXT文件中只有一列数据，没有表头。如果有表头，请添加 skiprows=N
        raw_wave = np.loadtxt(filepath)
    except Exception as e:
        print(f"读取错误 {filepath}: {e}")
        return None

    # 创建原始时间轴
    # 注意：有时候点数可能比 duration/original_dt 多一点或少一点，取 min 处理
    n_points_raw = len(raw_wave)
    t_old = np.linspace(0, (n_points_raw - 1) * original_dt, n_points_raw)

    # 创建目标时间轴 (0 到 30s，步长 0.01)
    n_points_target = int(duration / target_dt)
    t_new = np.linspace(0, duration, n_points_target)

    # 线性插值 (Resampling)
    f = interp1d(t_old, raw_wave, kind='linear', fill_value="extrapolate")
    wave_resampled = f(t_new)

    # 归一化策略：按该地震波的绝对值最大值进行缩放 (Peak Normalization)
    # 这样保留了波形的形状，同时将范围限制在 [-1, 1]
    max_val = np.max(np.abs(wave_resampled))
    if max_val > 0:
        wave_normalized = wave_resampled / max_val
    else:
        wave_normalized = wave_resampled  # 全0的情况

    return wave_normalized.astype(np.float32)


# ==============================================================================
# 3. 自定义 Dataset 类
# ==============================================================================
class SeismicDataset(Dataset):
    def __init__(self, file_list, config):
        self.samples = []
        self.seq_len = config['sequence_length']

        print(f"正在处理 {len(file_list)} 个文件...")

        # 预加载所有数据并切片
        # 注意：如果数据量过大导致内存溢出，需要改为在 __getitem__ 中读取文件
        for f_path in file_list:
            fname = os.path.basename(f_path)
            try:
                dt = parse_dt_from_filename(fname)
                wave = load_and_resample_file(f_path, dt, config['target_dt'], config['total_duration'])

                if wave is None: continue

                # 滑动窗口切片
                # 输入: wave[i : i+seq_len]
                # 标签: wave[i+seq_len] (预测下一个点)
                # 步长为1，尽可能多地生成样本
                L = len(wave)
                if L > self.seq_len:
                    # 为了节省内存，这里不存储整个序列，而是存储 (wave_id, start_index)
                    # 但为了速度，本示例直接存储切好的 Tensor (内存消耗大，但训练快)
                    # 下面使用一种折中方案：把所有波形拼接，记录索引
                    pass

                    # 简单方案：直接生成所有样本添加到列表 (适合中小规模数据集)
                for i in range(L - self.seq_len):
                    x = wave[i: i + self.seq_len]
                    y = wave[i + self.seq_len]
                    self.samples.append((x, y))

            except Exception as e:
                print(f"处理文件 {fname} 失败: {e}")

        print(f"数据集构建完成，共生成 {len(self.samples)} 个训练样本。")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        # x shape: (seq_len, 1)
        # y shape: (1)
        return torch.tensor(x).unsqueeze(-1), torch.tensor([y])


# ==============================================================================
# 4. 模型定义
# ==============================================================================
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x shape: (batch, seq_len, input_size)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # out shape: (batch, seq_len, hidden_size)
        out, _ = self.lstm(x, (h0, c0))

        # 取最后一个时间步的输出
        out = out[:, -1, :]
        out = self.fc(out)
        return out


# ==============================================================================
# 5. 主训练流程
# ==============================================================================
def main():
    # 1. 获取文件列表
    if not os.path.exists(CONFIG['data_dir']):
        print(f"错误: 目录 {CONFIG['data_dir']} 不存在，请创建并放入TXT文件。")
        # 模拟生成假数据文件用于代码演示（如果你运行代码没有数据）
        os.makedirs(CONFIG['data_dir'], exist_ok=True)
        print("正在生成模拟数据文件以演示...")
        with open(os.path.join(CONFIG['data_dir'], "RSN1_TEST_DT_0.0200.txt"), 'w') as f:
            # 30s, dt=0.02 -> 1500 points
            sim_data = np.sin(np.linspace(0, 30, 1500))
            np.savetxt(f, sim_data)

    all_files = [os.path.join(CONFIG['data_dir'], f) for f in os.listdir(CONFIG['data_dir']) if f.endswith('.txt')]

    # 2. 划分训练集和验证集 (按文件划分，确保泛化能力)
    train_files, val_files = train_test_split(all_files, test_size=(1 - CONFIG['train_split_ratio']), random_state=42)

    print("正在加载训练集...")
    train_dataset = SeismicDataset(train_files, CONFIG)
    print("正在加载验证集...")
    val_dataset = SeismicDataset(val_files, CONFIG)

    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True,
                              num_workers=CONFIG['num_workers'])
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False,
                            num_workers=CONFIG['num_workers'])

    # 3. 初始化模型
    model = LSTMModel(CONFIG['input_size'], CONFIG['hidden_size'], CONFIG['num_layers'], CONFIG['output_size']).to(
        CONFIG['device'])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])

    best_val_loss = float('inf')
    train_losses = []
    val_losses = []

    # 4. 训练循环
    print("开始训练...")
    for epoch in range(CONFIG['num_epochs']):
        model.train()
        epoch_train_loss = 0

        for i, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(CONFIG['device']), targets.to(CONFIG['device'])

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            epoch_train_loss += loss.item()

        avg_train_loss = epoch_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # 验证
        model.eval()
        epoch_val_loss = 0
        with torch.no_grad():
            for inputs, targets in enumerate(val_loader):
                # 修正: enumerate返回 (index, data)，data是 (inputs, targets)
                inputs, targets = inputs[1][0].to(CONFIG['device']), inputs[1][1].to(CONFIG['device'])
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                epoch_val_loss += loss.item()

        avg_val_loss = epoch_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        print(
            f"Epoch [{epoch + 1}/{CONFIG['num_epochs']}] Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")

        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), CONFIG['model_save_path'])
            print(f"--> 模型已保存 (Best Val Loss: {best_val_loss:.6f})")

    # 5. 绘制训练曲线
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.grid(True)
    plt.show()

    print("训练结束。")


if __name__ == "__main__":
    main()