from __future__ import annotations

from pathlib import Path
from typing import Any

from .base_backend import BaseDetectionBackend


class UltralyticsDetectionBackend(BaseDetectionBackend):
    def load(self) -> None:
        from ultralytics import YOLO

        model_path = Path(self.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"模型不存在: {model_path}")

        self.model = YOLO(str(model_path))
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

        results = self.model.predict(
            source=str(image_path),
            conf=float(conf),
            iou=float(iou),
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []

        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy()
        confs = boxes.conf.cpu().numpy()

        out: list[dict[str, Any]] = []
        for i in range(len(xyxy)):
            x1, y1, x2, y2 = xyxy[i]
            class_id = int(cls[i])
            confidence = float(confs[i])

            class_name = self.class_names[class_id] if 0 <= class_id < len(self.class_names) else f"cls_{class_id}"

            out.append(
                {
                    "x1": int(round(float(x1))),
                    "y1": int(round(float(y1))),
                    "x2": int(round(float(x2))),
                    "y2": int(round(float(y2))),
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": confidence,
                }
            )
        return out

    def get_model_info(self) -> dict[str, Any]:
        self.ensure_loaded()
        return {
            "backend_type": "ultralytics",
            "model_path": self.model_path,
            "class_names": self.class_names[:],
            "task_type": "detect",
        }
