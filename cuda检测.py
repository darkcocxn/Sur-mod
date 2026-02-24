import torch
import sys
import os
import platform
import subprocess


def check_cuda_status():
    print("=" * 60)
    print("CUDA Diagnostics & Availability Check")
    print("=" * 60)

    # --- 1. 基础环境信息 ---
    print(f"OS: {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python Version: {sys.version.split()[0]}")
    print(f"PyTorch Version: {torch.__version__}")
    
    # 检查 PyTorch 编译时的 CUDA 版本
    print(f"PyTorch built with CUDA: {torch.version.cuda}")
    
    # 检查 CuDNN
    if torch.backends.cudnn.is_available():
        print(f"CuDNN Version: {torch.backends.cudnn.version()}")
    else:
        print("CuDNN Version: Not available")

    print("-" * 60)

    # --- 2. 环境变量检查 ---
    cuda_visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if cuda_visible is not None:
        print(f"Environment 'CUDA_VISIBLE_DEVICES': {cuda_visible}")
    else:
        print("Environment 'CUDA_VISIBLE_DEVICES': Not set (All devices visible)")

    print("-" * 60)

    # --- 3. NVIDIA 驱动检查 (nvidia-smi) ---
    print("Checking NVIDIA Driver via nvidia-smi...")
    try:
        # 尝试运行 nvidia-smi 获取驱动状态
        result = subprocess.run(['nvidia-smi'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if result.returncode == 0:
            print("[SUCCESS] nvidia-smi found. Driver appears installed.")
            # 打印前几行显示版本信息
            for line in result.stdout.split('\n')[:3]:
                print(f"  {line}")
        else:
            print("[WARNING] nvidia-smi returned an error.")
            print(result.stderr)
    except FileNotFoundError:
        print("[ERROR] 'nvidia-smi' command not found. Is the NVIDIA driver installed and in PATH?")
    except Exception as e:
        print(f"[ERROR] Failed to run nvidia-smi: {e}")

    print("-" * 60)

    # --- 4. PyTorch CUDA 检测 ---
    print("Checking torch.cuda.is_available()...")
    cuda_available = torch.cuda.is_available()

    if cuda_available:
        print("\n[SUCCESS] CUDA is available! ✅")
        device_count = torch.cuda.device_count()
        print(f"GPU Device Count: {device_count}")

        for i in range(device_count):
            device_name = torch.cuda.get_device_name(i)
            prop = torch.cuda.get_device_properties(i)
            total_memory = prop.total_memory / (1024 ** 3)
            print(f" -> Device {i}: {device_name}")
            print(f"    Total Memory: {total_memory:.2f} GB")
            print(f"    Capability: {prop.major}.{prop.minor}")

        current_dev = torch.cuda.current_device()
        print(f"\nCurrent Active Device Index: {current_dev}")
    else:
        print("\n[WARNING] CUDA is NOT available. ❌")
        print("Possible reasons:")
        
        # 原因 1: PyTorch 安装的是 CPU 版本
        if torch.version.cuda is None:
            print("  1. You installed the CPU-only version of PyTorch.")
            print("     -> Reinstall PyTorch with CUDA support (check pytorch.org).")
        
        # 原因 2: 驱动问题 (参考上面的 nvidia-smi 输出)
        
        # 原因 3: 尝试强制初始化看报错
        print("  2. Attempting to initialize CUDA to capture specific error...")
        try:
            torch.cuda.init()
            if torch.cuda.device_count() == 0:
                print("     -> No CUDA devices found (device_count is 0).")
        except Exception as e:
            print(f"     -> Error during initialization: {e}")

    print("=" * 60)


if __name__ == "__main__":
    check_cuda_status()