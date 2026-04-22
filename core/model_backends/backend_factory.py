from __future__ import annotations

from pathlib import Path

from .base_backend import BaseDetectionBackend
from .ultralytics_backend import UltralyticsDetectionBackend
from .yolov5_backend import Yolov5DetectionBackend


class BackendFactory:
    @staticmethod
    def create_detection_backend(
        backend_type: str,
        model_path: str | Path,
        class_names: list[str] | None = None,
        **kwargs,
    ) -> BaseDetectionBackend:
        backend_type = str(backend_type or "").strip().lower()

        if backend_type in {"ultralytics", "yolov8", "yolo11", "yolov11", "v8", "v11", "yolov5u", "yolov5su"}:
            return UltralyticsDetectionBackend(model_path=model_path, class_names=class_names)

        if backend_type in {"yolov5", "v5"}:
            return Yolov5DetectionBackend(
                model_path=model_path,
                class_names=class_names,
                repo_or_dir=kwargs.get("repo_or_dir", "ultralytics/yolov5"),
                source_mode=kwargs.get("source_mode", "github"),
            )

        raise ValueError(f"不支持的检测后端类型: {backend_type}")
