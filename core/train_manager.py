from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import subprocess
import sys

from core.env_manager import EnvManager


class TrainManager:
    """
    负责构建 Ultralytics 训练命令，支持：
    1. 新训练（new）
    2. 继续微调（finetune）
    3. 断点续训（resume）

    当前主线仅支持：
    - YOLOv8
    - YOLOv5u
    - YOLO11
    """

    def __init__(self, project_data: dict[str, Any]) -> None:
        self.project_data = project_data
        self.project_root = Path(project_data["project_root"])
        self.runs_dir = self.project_root / project_data.get("runs_dir", "runs")
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.env_manager = EnvManager(self.project_root)

    def _resolve_device(self, requested: str) -> str:
        requested = str(requested or "auto").strip().lower()
        if requested != "auto":
            return requested

        probe_code = (
            "import sys\n"
            "try:\n"
            "    import torch\n"
            "    sys.exit(0 if torch.cuda.is_available() and torch.cuda.device_count() > 0 else 1)\n"
            "except Exception:\n"
            "    sys.exit(1)\n"
        )
        result = subprocess.run([sys.executable, "-c", probe_code])
        return "0" if result.returncode == 0 else "cpu"

    def _build_run_name(self, base_name: str, mode: str) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{base_name}_{mode}_{ts}"

    def _get_training_state(self) -> dict[str, Any]:
        return self.project_data.get("training_state") or {}

    def _normalize_model(self, model_value: str) -> str:
        value = str(model_value or "").strip()
        if not value:
            raise ValueError("模型不能为空")

        path_obj = Path(value)
        if path_obj.exists():
            return str(path_obj.resolve())

        return self.env_manager.normalize_ultralytics_model_name(value)

    def _is_external_model_path(self, model_value: str) -> bool:
        value = str(model_value or "").strip()
        if not value:
            return False
        return Path(value).exists()

    def _get_custom_model_path(self, train_cfg: dict[str, Any]) -> str:
        value = str(train_cfg.get("custom_model_path", "") or "").strip()
        if not value:
            return ""
        path_obj = Path(value)
        if not path_obj.exists():
            raise FileNotFoundError(f"自定义模型不存在: {value}")
        return str(path_obj.resolve())

    def resolve_train_spec(self, data_yaml_path: Path) -> dict[str, Any]:
        train_cfg = self.project_data.get("train_config") or {}
        training_state = self._get_training_state()

        train_mode = str(train_cfg.get("train_mode", "finetune")).strip().lower()
        if train_mode not in ("new", "finetune", "resume"):
            train_mode = "finetune"

        raw_base_model = str(train_cfg.get("model", "yolov8n.pt")).strip()
        normalized_base_model = self._normalize_model(raw_base_model)

        custom_model_path = self._get_custom_model_path(train_cfg)

        epochs = int(train_cfg.get("epochs", 100))
        imgsz = int(train_cfg.get("imgsz", 640))
        batch = int(train_cfg.get("batch", 16))
        device = self._resolve_device(str(train_cfg.get("device", "auto")))
        run_name = str(train_cfg.get("run_name", "exp")).strip() or "exp"

        current_best_model = str(training_state.get("current_best_model", "") or "").strip()
        last_checkpoint = str(training_state.get("last_checkpoint", "") or "").strip()
        auto_use_current_best = bool(training_state.get("auto_use_current_best", True))

        effective_model = normalized_base_model
        effective_model_source = "train_config.model"
        resume_checkpoint = ""

        if train_mode == "new":
            # new：只使用内置基础模型
            effective_model = normalized_base_model
            effective_model_source = "builtin_model"

        elif train_mode == "finetune":
            # finetune：current_best_model > custom_model_path
            if auto_use_current_best and current_best_model and Path(current_best_model).exists():
                effective_model = str(Path(current_best_model).resolve())
                effective_model_source = "training_state.current_best_model"
            elif custom_model_path:
                effective_model = custom_model_path
                effective_model_source = "train_config.custom_model_path"
            else:
                raise ValueError(
                    "finetune 模式下未找到可用微调起点。\n"
                    "请提供 current_best_model 或自定义模型路径。"
                )

        elif train_mode == "resume":
            # resume：resume_checkpoint > custom_model_path
            cfg_resume = str(train_cfg.get("resume_checkpoint", "") or "").strip()
            resume_checkpoint = cfg_resume or ""

            if resume_checkpoint:
                resume_path = Path(resume_checkpoint)
                if not resume_path.exists():
                    raise FileNotFoundError(f"断点续训文件不存在: {resume_checkpoint}")
                resume_checkpoint = str(resume_path.resolve())
                effective_model_source = "train_config.resume_checkpoint"
            elif custom_model_path:
                resume_checkpoint = custom_model_path
                effective_model_source = "train_config.custom_model_path"
            elif last_checkpoint:
                resume_path = Path(last_checkpoint)
                if not resume_path.exists():
                    raise FileNotFoundError(f"last_checkpoint 不存在: {last_checkpoint}")
                resume_checkpoint = str(resume_path.resolve())
                effective_model_source = "training_state.last_checkpoint"
            else:
                raise ValueError(
                    "resume 模式下未找到可用续训起点。\n"
                    "请提供 resume_checkpoint 或自定义模型路径。"
                )

        resolved_run_name = self._build_run_name(run_name, train_mode)
        expected_run_dir = self.runs_dir / resolved_run_name

        if train_mode == "resume":
            expected_run_dir = Path(resume_checkpoint).resolve().parent.parent

        return {
            "train_backend": str(train_cfg.get("train_backend", "ultralytics") or "ultralytics"),
            "supported_family": str(
                train_cfg.get("supported_family", "YOLOv8 / YOLOv5u / YOLO11")
                or "YOLOv8 / YOLOv5u / YOLO11"
            ),
            "mode": train_mode,
            "data_yaml_path": str(Path(data_yaml_path).resolve()),
            "base_model_raw": raw_base_model,
            "base_model": normalized_base_model,
            "base_model_is_external_path": self._is_external_model_path(normalized_base_model),
            "custom_model_path": custom_model_path,
            "effective_model": effective_model,
            "effective_model_source": effective_model_source,
            "resume_checkpoint": resume_checkpoint,
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "device": device,
            "run_name": resolved_run_name,
            "expected_run_dir": str(expected_run_dir),
        }

    def build_train_command(self, data_yaml_path: Path) -> tuple[list[str], dict[str, Any]]:
        spec = self.resolve_train_spec(data_yaml_path)

        if spec["mode"] == "resume":
            py_code = (
                "from ultralytics import YOLO;"
                f"model=YOLO(r'{spec['resume_checkpoint']}');"
                "model.train(resume=True)"
            )
            return [sys.executable, "-c", py_code], spec

        py_code = (
            "from ultralytics import YOLO;"
            f"model=YOLO(r'{spec['effective_model']}');"
            "model.train("
            f"data=r'{spec['data_yaml_path']}',"
            f"epochs={spec['epochs']},"
            f"imgsz={spec['imgsz']},"
            f"batch={spec['batch']},"
            f"device='{spec['device']}',"
            f"project=r'{str(self.runs_dir)}',"
            f"name=r'{spec['run_name']}',"
            "exist_ok=False)"
        )
        return [sys.executable, "-c", py_code], spec