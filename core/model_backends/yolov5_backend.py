from __future__ import annotations

from pathlib import Path
from typing import Any

from .base_backend import BaseDetectionBackend


class Yolov5DetectionBackend(BaseDetectionBackend):
    """
    第一版传统 YOLOv5 后端。
    默认走 torch.hub。
    如果你后面改成本地 yolov5 仓库，替换 load() 即可。
    """

    def __init__(
        self,
        model_path: str | Path,
        class_names: list[str] | None = None,
        repo_or_dir: str = "ultralytics/yolov5",
        source_mode: str = "github",
    ) -> None:
        super().__init__(model_path=model_path, class_names=class_names)
        self.repo_or_dir = repo_or_dir
        self.source_mode = source_mode

    def load(self) -> None:
        import torch

        model_path = Path(self.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"模型不存在: {model_path}")

        self.model = torch.hub.load(
            self.repo_or_dir,
            "custom",
            path=str(model_path),
            source=self.source_mode,
        )
        self.loaded = True

        if not self.class_names:
            names = getattr(self.model, "names", {}) or {}
            if isinstance(names, dict):
                self.class_names = [str(names[k]) for k in sorted(names.keys())]
            elif isinstance(names, list):
                self.class_names = [str(x) for x in names]

    def predict(
        self,
        image_path: str | Path,
        conf: float = 0.25,
        iou: float = 0.45,
    ) -> list[dict[str, Any]]:
        self.ensure_loaded()

        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"图片不存在: {image_path}")

        self.model.conf = float(conf)
        self.model.iou = float(iou)

        results = self.model(str(image_path))
        df = results.pandas().xyxy[0]

        out: list[dict[str, Any]] = []
        for _, row in df.iterrows():
            class_id = int(row["class"])
            class_name = self.class_names[class_id] if 0 <= class_id < len(self.class_names) else str(row.get("name", f"cls_{class_id}"))
            out.append(
                {
                    "x1": int(round(float(row["xmin"]))),
                    "y1": int(round(float(row["ymin"]))),
                    "x2": int(round(float(row["xmax"]))),
                    "y2": int(round(float(row["ymax"]))),
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": float(row["confidence"]),
                }
            )
        return out

    def get_model_info(self) -> dict[str, Any]:
        self.ensure_loaded()
        return {
            "backend_type": "yolov5",
            "model_path": self.model_path,
            "class_names": self.class_names[:],
            "task_type": "detect",
            "repo_or_dir": self.repo_or_dir,
            "source_mode": self.source_mode,
        }
