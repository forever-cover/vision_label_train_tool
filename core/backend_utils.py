from __future__ import annotations

from pathlib import Path


def infer_backend_type_from_model_path(model_path: str | Path) -> str:
    """
    第一版兜底判断：
    - yolov5u / yolov5su 这类仍归 ultralytics
    - 老式 yolov5 名称尝试归 yolov5
    - 其余默认 ultralytics
    """
    path = Path(model_path)
    name = path.name.lower()

    if "yolov5su" in name or "yolov5nu" in name or "yolov5mu" in name or "yolov5lu" in name or "yolov5xu" in name:
        return "ultralytics"

    if "yolov8" in name or "yolo11" in name or "yolov11" in name:
        return "ultralytics"

    if "yolov5" in name or name.startswith("v5"):
        return "yolov5"

    return "ultralytics"
