import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent


def print_header(title: str):
    print("=" * 80)
    print(title)
    print(f"Python: {sys.executable}")
    print(f"工作目录: {ROOT_DIR}")
    print("=" * 80)


def run_cmd(cmd, check=True):
    print(f"\n>>> {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=str(ROOT_DIR))
    if check and result.returncode != 0:
        raise RuntimeError(f"命令执行失败，返回码={result.returncode}")
    return result.returncode == 0


def find_nvidia_smi():
    # 1. 从 PATH 查
    exe = shutil.which("nvidia-smi")
    if exe and Path(exe).exists():
        return exe

    # 2. 用 where 查
    try:
        result = subprocess.run(
            ["where", "nvidia-smi"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=5,
            shell=False,
        )
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                p = line.strip().strip('"')
                if p and Path(p).exists():
                    return p
    except Exception:
        pass

    # 3. 常见固定路径
    candidate_paths = [
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        r"C:\Windows\System32\nvidia-smi.exe",
    ]
    for p in candidate_paths:
        if Path(p).exists():
            return p

    # 4. 尝试扫描常见目录
    possible_roots = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
        Path(os.environ.get("ProgramW6432", r"C:\Program Files")),
        Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32",
    ]

    for root in possible_roots:
        if not root.exists():
            continue
        try:
            for p in root.rglob("nvidia-smi.exe"):
                if p.exists():
                    return str(p)
        except Exception:
            pass

    return None


def query_nvidia_info():
    nvidia_smi = find_nvidia_smi()
    print(f"[DEBUG] find_nvidia_smi -> {nvidia_smi}")

    if not nvidia_smi:
        print(f"[DEBUG] PATH = {os.environ.get('PATH', '')}")
        return {
            "available": False,
            "nvidia_smi_path": None,
            "gpu_name": None,
            "driver_version": None,
            "raw_output": "未找到 nvidia-smi",
        }

    try:
        result = subprocess.run(
            [nvidia_smi, "--query-gpu=name,driver_version", "--format=csv,noheader"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="ignore",
            timeout=10,
            shell=False,
        )

        if result.returncode != 0:
            return {
                "available": False,
                "nvidia_smi_path": nvidia_smi,
                "gpu_name": None,
                "driver_version": None,
                "raw_output": result.stderr or result.stdout or "nvidia-smi 执行失败",
            }

        lines = [x.strip() for x in result.stdout.splitlines() if x.strip()]
        if not lines:
            return {
                "available": False,
                "nvidia_smi_path": nvidia_smi,
                "gpu_name": None,
                "driver_version": None,
                "raw_output": "nvidia-smi 输出为空",
            }

        first = lines[0]
        parts = [x.strip() for x in first.split(",")]
        gpu_name = parts[0] if len(parts) >= 1 else None
        driver_version = parts[1] if len(parts) >= 2 else None

        return {
            "available": True,
            "nvidia_smi_path": nvidia_smi,
            "gpu_name": gpu_name,
            "driver_version": driver_version,
            "raw_output": result.stdout,
        }
    except Exception as e:
        return {
            "available": False,
            "nvidia_smi_path": nvidia_smi,
            "gpu_name": None,
            "driver_version": None,
            "raw_output": str(e),
        }


def install_requirements_file(file_name: str):
    req_path = ROOT_DIR / file_name
    if not req_path.exists():
        raise FileNotFoundError(f"依赖文件不存在: {req_path}")

    run_cmd([sys.executable, "-m", "pip", "install", "-r", str(req_path)])


def install_base_requirements():
    install_requirements_file("requirements.txt")


def install_cpu_training_env():
    install_requirements_file("requirements-cpu.txt")


def install_gpu_training_env(cuda_tag: str):
    if cuda_tag not in ("cu121", "cu118"):
        raise ValueError(f"不支持的 CUDA 标签: {cuda_tag}")
    install_requirements_file(f"requirements-gpu-{cuda_tag}.txt")


def verify_torch():
    code = (
        "import torch\n"
        "print('torch_version=', torch.__version__)\n"
        "print('cuda_available=', torch.cuda.is_available())\n"
        "print('cuda_device_count=', torch.cuda.device_count())\n"
    )
    return run_cmd([sys.executable, "-c", code], check=False)


def torch_cuda_available():
    code = (
        "import torch, sys\n"
        "sys.exit(0 if torch.cuda.is_available() else 1)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT_DIR))
    return result.returncode == 0


def try_install_gpu_then_fallback():
    info = query_nvidia_info()

    if not info["available"]:
        print("未检测到可用的 nvidia-smi，默认回退到 CPU 训练环境")
        install_cpu_training_env()
        return "cpu"

    print(f"检测到 NVIDIA GPU: {info['gpu_name'] or '未知'}")
    print(f"驱动版本: {info['driver_version'] or '未知'}")
    print(f"nvidia-smi 路径: {info['nvidia_smi_path']}")

    for cuda_tag in ("cu121", "cu118"):
        print(f"\n尝试安装 GPU 训练环境: {cuda_tag}")
        try:
            install_gpu_training_env(cuda_tag)
            verify_torch()
            if torch_cuda_available():
                print(f"GPU 训练环境安装成功: {cuda_tag}")
                return cuda_tag
            print(f"{cuda_tag} 已安装，但 torch 未识别到 CUDA，继续尝试下一种。")
        except Exception as e:
            print(f"{cuda_tag} 安装失败: {e}")

    print("\nGPU 训练环境安装未成功，自动回退到 CPU 训练环境")
    install_cpu_training_env()
    return "cpu"


def main():
    parser = argparse.ArgumentParser(description="自动安装/修复 vision_label_train_tool 训练环境")
    parser.add_argument("--cpu", action="store_true", help="强制安装 CPU 训练环境")
    parser.add_argument("--gpu", choices=["cu121", "cu118"], help="强制安装指定 GPU 训练环境")
    args = parser.parse_args()

    print_header("环境自动安装开始")

    run_cmd([sys.executable, "-m", "pip", "install", "--upgrade", "pip"], check=False)

    # 先装基础 GUI 依赖，确保软件能启动
    install_base_requirements()

    # 再装训练环境
    if args.cpu:
        install_cpu_training_env()
        target = "cpu"
    elif args.gpu:
        install_gpu_training_env(args.gpu)
        target = args.gpu
    else:
        target = try_install_gpu_then_fallback()

    print_header("环境安装完成")
    print(f"最终环境目标: {target}")
    print("建议执行以下命令验证：")
    print(
        rf'{sys.executable} -c "import torch; print(torch.__version__); '
        r'print(torch.cuda.is_available()); print(torch.cuda.device_count())"'
    )


if __name__ == "__main__":
    main()