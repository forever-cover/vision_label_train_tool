from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

from core.model_manager import ModelManager


class ExportManager:
    SUPPORTED_FORMATS: list[dict[str, str]] = [
        {"key": "onnx", "label": "ONNX"},
        {"key": "openvino", "label": "OpenVINO"},
        {"key": "engine", "label": "TensorRT Engine"},
        {"key": "torchscript", "label": "TorchScript"},
        {"key": "ncnn", "label": "NCNN"},
    ]

    DIRECTORY_FORMATS = {"openvino", "ncnn"}
    FILE_FORMATS = {"onnx", "engine", "torchscript"}

    @staticmethod
    def list_available_models(project_data: dict[str, Any] | None) -> list[dict[str, str]]:
        if not project_data:
            return []
        return ModelManager.list_available_models(project_data)

    @staticmethod
    def get_default_export_dir(project_data: dict[str, Any] | None) -> str:
        if not project_data:
            return ""
        project_root = Path(project_data["project_root"])
        export_dir = project_root / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)
        return str(export_dir.resolve())

    @staticmethod
    def _validate_model_path(model_path: str | Path) -> Path:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"模型不存在: {path}")
        if not path.is_file():
            raise ValueError(f"不是有效模型文件: {path}")
        if path.suffix.lower() != ".pt":
            raise ValueError(f"只支持导出 .pt 模型文件: {path}")
        return path.resolve()

    @staticmethod
    def _validate_output_dir(output_dir: str | Path) -> Path:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path.resolve()

    @staticmethod
    def _resolve_device(requested: str) -> str:
        requested = str(requested or "auto").strip().lower()

        if requested != "auto":
            return requested

        try:
            import torch
            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                return "0"
        except Exception:
            pass

        return "cpu"

    @staticmethod
    def _resolve_result_path(result: Any, fallback_model_path: Path, export_format: str) -> Path:
        """
        Ultralytics export() 的返回值通常是最终导出文件/目录路径。
        若返回值异常，则按常见导出规则做兜底推断。
        """
        if isinstance(result, (str, Path)):
            path = Path(result)
            if path.exists():
                return path.resolve()

            # 有些情况下返回相对路径
            if not path.is_absolute():
                candidate = (Path.cwd() / path).resolve()
                if candidate.exists():
                    return candidate

        model_dir = fallback_model_path.parent
        stem = fallback_model_path.stem

        if export_format == "onnx":
            candidate = model_dir / f"{stem}.onnx"
            if candidate.exists():
                return candidate.resolve()

        if export_format == "engine":
            candidate = model_dir / f"{stem}.engine"
            if candidate.exists():
                return candidate.resolve()

        if export_format == "torchscript":
            candidate = model_dir / f"{stem}.torchscript"
            if candidate.exists():
                return candidate.resolve()

        if export_format == "openvino":
            candidate = model_dir / f"{stem}_openvino_model"
            if candidate.exists():
                return candidate.resolve()

        if export_format == "ncnn":
            candidate = model_dir / f"{stem}_ncnn_model"
            if candidate.exists():
                return candidate.resolve()

        raise RuntimeError(f"无法定位导出结果，export()返回值: {result!r}")

    @staticmethod
    def _safe_remove_path(path: Path) -> None:
        if not path.exists():
            return
        if path.is_file():
            path.unlink()
        else:
            shutil.rmtree(path)

    @staticmethod
    def _copy_export_result_to_output(
        result_path: Path,
        export_root: Path,
        model_file: Path,
        export_format: str,
    ) -> Path:
        """
        把实际导出的文件/目录复制到用户自定义输出目录。
        """
        export_name = f"{model_file.stem}_{export_format}"
        target_base = export_root / export_name

        if result_path.is_file():
            target_base.mkdir(parents=True, exist_ok=True)
            target_file = target_base / result_path.name
            if target_file.exists():
                target_file.unlink()
            shutil.copy2(result_path, target_file)
            return target_file.resolve()

        if result_path.is_dir():
            if target_base.exists():
                shutil.rmtree(target_base)
            shutil.copytree(result_path, target_base)
            return target_base.resolve()

        raise RuntimeError(f"导出结果既不是文件也不是目录: {result_path}")

    @staticmethod
    def export_model(
        model_path: str | Path,
        export_format: str,
        output_dir: str | Path,
        imgsz: int = 640,
        device: str = "cpu",
        half: bool = False,
        int8: bool = False,
    ) -> dict[str, Any]:
        from ultralytics import YOLO

        model_file = ExportManager._validate_model_path(model_path)
        export_root = ExportManager._validate_output_dir(output_dir)

        export_format = str(export_format).strip().lower()
        if export_format not in {item["key"] for item in ExportManager.SUPPORTED_FORMATS}:
            raise ValueError(f"不支持的导出格式: {export_format}")

        resolved_device = ExportManager._resolve_device(device)

        model = YOLO(str(model_file))

        # 不再依赖 cwd 控制输出位置，只执行真实导出
        result = model.export(
            format=export_format,
            imgsz=int(imgsz),
            device=resolved_device,
            half=bool(half),
            int8=bool(int8),
        )

        actual_result_path = ExportManager._resolve_result_path(result, model_file, export_format)

        if not actual_result_path.exists():
            raise RuntimeError(f"导出结果不存在: {actual_result_path}")

        final_output_path = ExportManager._copy_export_result_to_output(
            result_path=actual_result_path,
            export_root=export_root,
            model_file=model_file,
            export_format=export_format,
        )

        return {
            "ok": True,
            "model_path": str(model_file),
            "format": export_format,
            "output_dir": str(export_root.resolve()),
            "resolved_device": resolved_device,
            "actual_result_path": str(actual_result_path.resolve()),
            "result_path": str(final_output_path.resolve()),
            "message": "模型导出完成",
        }