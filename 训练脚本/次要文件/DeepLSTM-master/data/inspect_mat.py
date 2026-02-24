"""
MAT文件数据形状查看工具
用于直观展示MAT文件中每个变量的名称、类型和形状
"""

import scipy.io as sio
import numpy as np
from pathlib import Path

# ==================== 可调参数 ====================
# MAT文件路径（支持相对路径或绝对路径）
MAT_FILE_PATH = r"X:\pyproject\Sur-Mod\DeepLSTM-master\data\data_BoucWen.mat"

# 数据预览时显示的元素数量
PREVIEW_COUNT = 5

# 是否显示详细信息（包含数值范围、内存占用等）
SHOW_DETAILS = True

# 是否显示数据预览
SHOW_PREVIEW = True
# =================================================


def inspect_mat(mat_path: str):
    """
    加载并展示MAT文件中所有变量的信息
    """
    mat_path = Path(mat_path)
    
    if not mat_path.exists():
        print(f"❌ 错误: 文件不存在 - {mat_path}")
        return
    
    print(f"\n{'='*60}")
    print(f"📁 MAT文件: {mat_path.name}")
    print(f"📍 路径: {mat_path.absolute()}")
    print(f"{'='*60}\n")
    
    try:
        data = sio.loadmat(str(mat_path))
    except Exception as e:
        print(f"❌ 加载MAT文件失败: {e}")
        return
    
    # 过滤掉MATLAB内部变量
    user_vars = {k: v for k, v in data.items() if not k.startswith('__')}
    
    if not user_vars:
        print("⚠️ 文件中没有用户数据变量")
        return
    
    print(f"📊 共发现 {len(user_vars)} 个变量:\n")
    print(f"{'序号':<6}{'变量名':<25}{'类型':<20}{'形状':<20}{'元素数量'}")
    print("-" * 85)
    
    for i, (name, value) in enumerate(user_vars.items(), 1):
        if isinstance(value, np.ndarray):
            dtype = str(value.dtype)
            shape = str(value.shape)
            size = value.size
        else:
            dtype = type(value).__name__
            shape = "N/A"
            size = "N/A"
        
        print(f"{i:<6}{name:<25}{dtype:<20}{shape:<20}{size}")
    
    print(f"\n{'='*60}")
    
    # 详细展示每个变量
    if SHOW_DETAILS:
        print("\n📋 详细信息:\n")
        for name, value in user_vars.items():
            print(f"┌─ {name}")
            if isinstance(value, np.ndarray):
                print(f"│  类型: {value.dtype}")
                print(f"│  形状: {value.shape}")
                print(f"│  维度: {value.ndim}D")
                print(f"│  元素总数: {value.size}")
                print(f"│  内存占用: {value.nbytes / 1024:.2f} KB")
                
                if np.issubdtype(value.dtype, np.number):
                    print(f"│  最小值: {np.nanmin(value):.6g}")
                    print(f"│  最大值: {np.nanmax(value):.6g}")
                    print(f"│  均值: {np.nanmean(value):.6g}")
                
                if SHOW_PREVIEW:
                    flat = value.flatten()
                    count = min(PREVIEW_COUNT, len(flat))
                    preview = flat[:count]
                    print(f"│  预览: {preview}{'...' if len(flat) > count else ''}")
            else:
                print(f"│  类型: {type(value).__name__}")
                print(f"│  值: {value}")
            print(f"└{'─'*40}\n")


if __name__ == "__main__":
    inspect_mat(MAT_FILE_PATH)
