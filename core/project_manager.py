from datetime import datetime
from pathlib import Path
from typing import Any

from utils.yaml_io import load_yaml, save_yaml


class ProjectManager:
    """
    负责：
    1. 创建项目目录结构
    2. 生成 project.yaml
    3. 加载已有项目
    4. 更新项目配置
    """

    PROJECT_FILE_NAME = "project.yaml"

    def __init__(self) -> None:
        self.current_project: dict[str, Any] | None = None

    @staticmethod
    def _build_default_train_config() -> dict[str, Any]:
        return {
            "train_backend": "ultralytics",
            "supported_family": "YOLOv8 / YOLOv5u / YOLO11",
            "train_mode": "finetune",
            "model": "yolov8n.pt",
            "resume_checkpoint": "",
            "epochs": 100,
            "imgsz": 640,
            "batch": 16,
            "device": "auto",
            "val_ratio": 0.2,
            "split_seed": 42,
            "dataset_dir_name": "yolo_dataset",
            "run_name": "exp",
        }

    @staticmethod
    def _build_default_training_state() -> dict[str, Any]:
        return {
            "auto_use_current_best": True,
            "current_best_version": "",
            "current_best_model": "",
            "current_best_model_versioned": "",
            "last_checkpoint": "",
        }

    @staticmethod
    def _build_default_prelabel_config() -> dict[str, Any]:
        return {
            "last_model_path": "",
            "backend_type": "ultralytics",
            "conf": 0.25,
            "iou": 0.45,
            "skip_existing": True,
        }

    @staticmethod
    def _build_default_export_config() -> dict[str, Any]:
        return {
            "export_target": "ultralytics_only",
            "dataset_dir_name": "yolo_dataset",
            "val_ratio": 0.2,
            "split_seed": 42,

            # 兼容旧调用链
            "generate_train_script": True,
            "train_script_type": "ultralytics",
            "train_model": "yolov8n.pt",
            "train_epochs": 100,
            "train_imgsz": 640,
            "train_batch": 16,
            "train_device": "auto",
            "train_workers": 8,
            "train_project": "runs/train",
            "train_name": "exp",

            # Ultralytics 包
            "generate_ultralytics_script": True,
            "ultra_model": "yolov8n.pt",
            "ultra_epochs": 100,
            "ultra_imgsz": 640,
            "ultra_batch": 16,
            "ultra_device": "auto",
            "ultra_workers": 8,
            "ultra_project": "runs/train",
            "ultra_name": "exp",

            # Legacy YOLOv5 包
            "generate_legacy_script": True,
            "generate_yolov5_bat": True,
            "yolov5_root": "",
            "legacy_export_base_dir": "",
            "legacy_export_dir": "",
            "legacy_weights": "yolov5s.pt",
            "legacy_epochs": 100,
            "legacy_imgsz": 640,
            "legacy_batch": 16,
            "legacy_device": "0",
            "legacy_workers": 8,
            "legacy_project": "runs/train",
            "legacy_name": "exp",
        }

    @staticmethod
    def _build_default_import_dataset_config() -> dict[str, Any]:
        return {
            "dataset_root": "",
            "import_train": True,
            "import_val": True,
            "overwrite_class_names": False,
        }

    @classmethod
    def build_project_data(cls, project_name: str, project_dir: Path, class_names: list[str]) -> dict[str, Any]:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        return {
            "project_name": project_name,
            "task_type": "detect",
            "project_root": str(project_dir.resolve()),
            "images_dir": "images",
            "labels_dir": "labels",
            "labels_meta_dir": "labels_meta",
            "models_dir": "models",
            "runs_dir": "runs",
            "cache_dir": "cache",
            "exports_dir": "exports",
            "class_names": class_names,
            "train_config": cls._build_default_train_config(),
            "training_state": cls._build_default_training_state(),
            "prelabel_config": cls._build_default_prelabel_config(),
            "export_config": cls._build_default_export_config(),
            "import_dataset_config": cls._build_default_import_dataset_config(),
            "created_at": now_str,
            "updated_at": now_str,
        }

    def create_project(self, base_dir: str, project_name: str, class_names: list[str]) -> dict[str, Any]:
        if not project_name.strip():
            raise ValueError("项目名称不能为空")

        if not class_names:
            raise ValueError("类别列表不能为空")

        base_path = Path(base_dir)
        project_dir = base_path / project_name

        if project_dir.exists():
            raise FileExistsError(f"项目目录已存在: {project_dir}")

        (project_dir / "images").mkdir(parents=True, exist_ok=False)
        (project_dir / "labels").mkdir(parents=True, exist_ok=False)
        (project_dir / "labels_meta").mkdir(parents=True, exist_ok=False)
        (project_dir / "models").mkdir(parents=True, exist_ok=False)
        (project_dir / "runs").mkdir(parents=True, exist_ok=False)
        (project_dir / "cache").mkdir(parents=True, exist_ok=False)
        (project_dir / "exports").mkdir(parents=True, exist_ok=False)

        project_data = self.build_project_data(
            project_name=project_name,
            project_dir=project_dir,
            class_names=class_names,
        )

        project_yaml_path = project_dir / self.PROJECT_FILE_NAME
        save_yaml(project_data, project_yaml_path)

        self.current_project = project_data
        return project_data

    def load_project(self, project_yaml_path: str) -> dict[str, Any]:
        yaml_path = Path(project_yaml_path)

        if not yaml_path.exists():
            raise FileNotFoundError(f"项目文件不存在: {yaml_path}")

        if yaml_path.name != self.PROJECT_FILE_NAME:
            raise ValueError("请选择 project.yaml 文件")

        project_data = load_yaml(yaml_path)

        required_keys = [
            "project_name",
            "task_type",
            "project_root",
            "images_dir",
            "labels_dir",
            "models_dir",
            "runs_dir",
            "class_names",
        ]

        for key in required_keys:
            if key not in project_data:
                raise ValueError(f"项目配置缺少必要字段: {key}")

        default_train_cfg = self._build_default_train_config()
        project_data["train_config"] = {
            **default_train_cfg,
            **(project_data.get("train_config") or {}),
        }

        default_training_state = self._build_default_training_state()
        project_data["training_state"] = {
            **default_training_state,
            **(project_data.get("training_state") or {}),
        }

        default_prelabel_config = self._build_default_prelabel_config()
        project_data["prelabel_config"] = {
            **default_prelabel_config,
            **(project_data.get("prelabel_config") or {}),
        }

        default_export_config = self._build_default_export_config()
        project_data["export_config"] = {
            **default_export_config,
            **(project_data.get("export_config") or {}),
        }

        default_import_dataset_config = self._build_default_import_dataset_config()
        project_data["import_dataset_config"] = {
            **default_import_dataset_config,
            **(project_data.get("import_dataset_config") or {}),
        }

        if "labels_meta_dir" not in project_data:
            project_data["labels_meta_dir"] = "labels_meta"

        self.current_project = project_data
        return project_data

    def save_current_project(self) -> None:
        if not self.current_project:
            raise ValueError("当前没有已加载项目")

        project_root = Path(self.current_project["project_root"])
        project_yaml_path = project_root / self.PROJECT_FILE_NAME
        self.current_project["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        save_yaml(self.current_project, project_yaml_path)

    def update_train_config(self, train_config: dict[str, Any]) -> None:
        if not self.current_project:
            raise ValueError("当前没有已加载项目")

        current_cfg = self.current_project.get("train_config") or {}
        current_cfg.update(train_config)
        self.current_project["train_config"] = current_cfg
        self.save_current_project()

    def update_export_config(self, export_config: dict[str, Any]) -> None:
        if not self.current_project:
            raise ValueError("当前没有已加载项目")

        current_cfg = self.current_project.get("export_config") or {}
        current_cfg.update(export_config)
        self.current_project["export_config"] = current_cfg
        self.save_current_project()

    def update_import_dataset_config(self, import_dataset_config: dict[str, Any]) -> None:
        if not self.current_project:
            raise ValueError("当前没有已加载项目")

        current_cfg = self.current_project.get("import_dataset_config") or {}
        current_cfg.update(import_dataset_config)
        self.current_project["import_dataset_config"] = current_cfg
        self.save_current_project()