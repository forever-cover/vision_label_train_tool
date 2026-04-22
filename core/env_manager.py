import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


class EnvManager:
    """
    负责：
    1. 检测当前 Python / Torch / NVIDIA 环境
    2. 推荐安装目标（cpu / cu118 / cu121）
    3. 提供 Ultralytics 训练支持模型列表
    4. 规范化 Ultralytics 模型名（尤其是 yolov5 -> yolov5u）
    """

    CUDA121_MIN_DRIVER = 525.0
    CUDA118_MIN_DRIVER = 450.0

    ULTRALYTICS_SUPPORTED_TRAIN_MODELS = [
        "yolov8n.pt",
        "yolov8s.pt",
        "yolov8m.pt",
        "yolov8l.pt",
        "yolov8x.pt",
        "yolov5nu.pt",
        "yolov5su.pt",
        "yolov5mu.pt",
        "yolov5lu.pt",
        "yolov5xu.pt",
        "yolo11n.pt",
        "yolo11s.pt",
        "yolo11m.pt",
        "yolo11l.pt",
        "yolo11x.pt",
    ]

    YOLOV5_LEGACY_TO_U_MAP = {
        "yolov5n.pt": "yolov5nu.pt",
        "yolov5s.pt": "yolov5su.pt",
        "yolov5m.pt": "yolov5mu.pt",
        "yolov5l.pt": "yolov5lu.pt",
        "yolov5x.pt": "yolov5xu.pt",
    }

    def __init__(self, project_root: str | Path | None = None) -> None:
        self.project_root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[1]

    @staticmethod
    def find_nvidia_smi() -> str | None:
        exe = shutil.which("nvidia-smi")
        if exe and Path(exe).exists():
            return exe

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

        candidate_paths = [
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
            r"C:\Windows\System32\nvidia-smi.exe",
        ]
        for p in candidate_paths:
            if Path(p).exists():
                return p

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

    @staticmethod
    def _parse_driver_version(driver_version: str | None) -> float | None:
        if not driver_version:
            return None

        try:
            main_part = str(driver_version).strip().split()[0]
            parts = main_part.split(".")
            if not parts:
                return None

            if len(parts) == 1:
                return float(parts[0])

            return float(f"{parts[0]}.{parts[1]}")
        except Exception:
            return None

    def detect_nvidia(self) -> dict[str, Any]:
        nvidia_smi = self.find_nvidia_smi()
        if not nvidia_smi:
            return {
                "available": False,
                "nvidia_smi_path": None,
                "gpu_name": None,
                "driver_version": None,
                "driver_version_value": None,
                "message": "未找到 nvidia-smi",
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
                    "driver_version_value": None,
                    "message": result.stderr or result.stdout or "nvidia-smi 执行失败",
                }

            lines = [x.strip() for x in result.stdout.splitlines() if x.strip()]
            if not lines:
                return {
                    "available": False,
                    "nvidia_smi_path": nvidia_smi,
                    "gpu_name": None,
                    "driver_version": None,
                    "driver_version_value": None,
                    "message": "nvidia-smi 输出为空",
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
                "driver_version_value": self._parse_driver_version(driver_version),
                "message": "检测到 NVIDIA GPU",
            }
        except Exception as e:
            return {
                "available": False,
                "nvidia_smi_path": nvidia_smi,
                "gpu_name": None,
                "driver_version": None,
                "driver_version_value": None,
                "message": str(e),
            }

    @staticmethod
    def detect_torch() -> dict[str, Any]:
        probe_code = (
            "import json\n"
            "try:\n"
            "    import torch\n"
            "    data = {\n"
            "        'installed': True,\n"
            "        'version': str(torch.__version__),\n"
            "        'cuda_available': bool(torch.cuda.is_available()),\n"
            "        'cuda_device_count': int(torch.cuda.device_count()),\n"
            "    }\n"
            "except Exception as e:\n"
            "    data = {\n"
            "        'installed': False,\n"
            "        'version': None,\n"
            "        'cuda_available': False,\n"
            "        'cuda_device_count': 0,\n"
            "        'error': str(e),\n"
            "    }\n"
            "print(json.dumps(data, ensure_ascii=False))\n"
        )

        try:
            result = subprocess.run(
                [sys.executable, "-c", probe_code],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="ignore",
                timeout=30,
                shell=False,
            )
            if result.returncode != 0 and not result.stdout.strip():
                return {
                    "installed": False,
                    "version": None,
                    "cuda_available": False,
                    "cuda_device_count": 0,
                    "error": result.stderr.strip() or "torch 探测失败",
                }

            import json
            return json.loads(result.stdout.strip())
        except Exception as e:
            return {
                "installed": False,
                "version": None,
                "cuda_available": False,
                "cuda_device_count": 0,
                "error": str(e),
            }

    def recommend_install_target(self) -> dict[str, Any]:
        nvidia_info = self.detect_nvidia()

        if not nvidia_info.get("available"):
            return {
                "target": "cpu",
                "reason": "未检测到 NVIDIA GPU 或 nvidia-smi，不安装 GPU 环境",
            }

        driver_value = nvidia_info.get("driver_version_value")
        if driver_value is None:
            return {
                "target": "cpu",
                "reason": "无法解析驱动版本，回退到 CPU 环境",
            }

        if driver_value >= self.CUDA121_MIN_DRIVER:
            return {
                "target": "cu121",
                "reason": f"驱动版本 {nvidia_info.get('driver_version')} >= {self.CUDA121_MIN_DRIVER}，优先安装 cu121",
            }

        if driver_value >= self.CUDA118_MIN_DRIVER:
            return {
                "target": "cu118",
                "reason": f"驱动版本 {nvidia_info.get('driver_version')} >= {self.CUDA118_MIN_DRIVER} 且 < {self.CUDA121_MIN_DRIVER}，安装 cu118",
            }

        return {
            "target": "cpu",
            "reason": f"驱动版本 {nvidia_info.get('driver_version')} < {self.CUDA118_MIN_DRIVER}，回退到 CPU 环境",
        }

    def get_environment_status(self) -> dict[str, Any]:
        py_info = {
            "python_executable": sys.executable,
            "python_version": sys.version.split()[0],
        }
        nvidia_info = self.detect_nvidia()
        torch_info = self.detect_torch()
        install_target_info = self.recommend_install_target()

        if torch_info.get("installed") and torch_info.get("cuda_available") and torch_info.get("cuda_device_count", 0) > 0:
            recommended_device = "0"
        else:
            recommended_device = "cpu"

        return {
            **py_info,
            "nvidia": nvidia_info,
            "torch": torch_info,
            "recommended_device": recommended_device,
            "recommended_install_target": install_target_info.get("target", "cpu"),
            "recommended_install_reason": install_target_info.get("reason", ""),
            "supported_train_models": self.get_supported_train_models(),
            "supported_family": "YOLOv8 / YOLOv5u / YOLO11",
        }

    def get_status_text(self) -> str:
        status = self.get_environment_status()
        torch_info = status["torch"]
        nvidia_info = status["nvidia"]

        parts = [
            f"Python {status['python_version']}",
            f"Torch: {torch_info['version'] if torch_info.get('installed') else '未安装'}",
            f"CUDA可用: {'是' if torch_info.get('cuda_available') else '否'}",
            f"GPU数: {torch_info.get('cuda_device_count', 0)}",
            f"推荐device: {status['recommended_device']}",
            f"推荐训练环境: {status.get('recommended_install_target', 'cpu')}",
            f"训练支持: {status.get('supported_family', 'YOLOv8 / YOLOv5u / YOLO11')}",
        ]

        if nvidia_info.get("available"):
            parts.append(f"显卡: {nvidia_info.get('gpu_name')}")
            parts.append(f"驱动: {nvidia_info.get('driver_version')}")
        else:
            parts.append("显卡: 未检测到 NVIDIA")

        return " | ".join(parts)

    def get_python_executable(self) -> str:
        return sys.executable

    def get_project_root(self) -> Path:
        return self.project_root

    def get_requirements_path(self, file_name: str) -> Path:
        path = self.project_root / file_name
        if not path.exists():
            raise FileNotFoundError(f"未找到依赖文件: {path}")
        return path

    def get_supported_train_models(self) -> list[str]:
        return self.ULTRALYTICS_SUPPORTED_TRAIN_MODELS[:]

    def normalize_ultralytics_model_name(self, model_name: str) -> str:
        value = str(model_name or "").strip()
        if not value:
            return value

        lower_value = value.lower()

        if lower_value in self.YOLOV5_LEGACY_TO_U_MAP:
            return self.YOLOV5_LEGACY_TO_U_MAP[lower_value]

        for name in self.ULTRALYTICS_SUPPORTED_TRAIN_MODELS:
            if lower_value == name.lower():
                return name

        return value

    def is_supported_ultralytics_model_name(self, model_name: str) -> bool:
        normalized = self.normalize_ultralytics_model_name(model_name)
        if not normalized:
            return False
        return normalized.lower() in {
            name.lower() for name in self.ULTRALYTICS_SUPPORTED_TRAIN_MODELS
        }

    @staticmethod
    def resolve_train_device(device_value: str) -> str:
        value = str(device_value).strip().lower()
        if value == "auto":
            torch_info = EnvManager.detect_torch()
            if torch_info.get("installed") and torch_info.get("cuda_available") and torch_info.get("cuda_device_count", 0) > 0:
                return "0"
            return "cpu"
        return device_value