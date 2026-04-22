from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal

from core.model_backends.backend_factory import BackendFactory


class PrelabelWorkerMultiBackend(QObject):
    """
    这是 prelabel_worker.py 的多后端骨架示例，不是直接覆盖版。
    你可以把里面的核心逻辑迁移到你当前项目的 PrelabelWorker 中。
    """
    progress = Signal(int, int, str)
    image_done = Signal(str, object)
    error = Signal(str, str)
    finished = Signal(object)

    def __init__(
        self,
        image_paths: list[str],
        model_path: str,
        project_class_names: list[str],
        backend_type: str = "ultralytics",
        conf: float = 0.25,
        iou: float = 0.45,
        backend_kwargs: dict[str, Any] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.image_paths = image_paths
        self.model_path = model_path
        self.project_class_names = project_class_names
        self.backend_type = backend_type
        self.conf = conf
        self.iou = iou
        self.backend_kwargs = backend_kwargs or {}

    def _build_name_to_project_id_map(self) -> dict[str, int]:
        return {str(name): idx for idx, name in enumerate(self.project_class_names)}

    def run(self) -> None:
        total = len(self.image_paths)
        success_count = 0
        error_count = 0
        skipped_class_count = 0

        try:
            backend = BackendFactory.create_detection_backend(
                backend_type=self.backend_type,
                model_path=self.model_path,
                class_names=None,
                **self.backend_kwargs,
            )
            backend.load()
            name_to_project_id = self._build_name_to_project_id_map()

            for idx, image_path in enumerate(self.image_paths, start=1):
                image_name = Path(image_path).name
                self.progress.emit(idx, total, image_name)

                try:
                    preds = backend.predict(
                        image_path=image_path,
                        conf=self.conf,
                        iou=self.iou,
                    )

                    yolo_boxes: list[dict[str, Any]] = []
                    for pred in preds:
                        class_name = str(pred["class_name"])
                        if class_name not in name_to_project_id:
                            skipped_class_count += 1
                            continue

                        yolo_boxes.append(
                            {
                                "x1": int(pred["x1"]),
                                "y1": int(pred["y1"]),
                                "x2": int(pred["x2"]),
                                "y2": int(pred["y2"]),
                                "class_id": int(name_to_project_id[class_name]),
                                "source": "auto",
                                "confidence": float(pred["confidence"]),
                            }
                        )

                    self.image_done.emit(image_name, yolo_boxes)
                    success_count += 1

                except Exception as e:
                    error_count += 1
                    self.error.emit(image_name, str(e))

            self.finished.emit(
                {
                    "ok": True,
                    "total": total,
                    "success_count": success_count,
                    "error_count": error_count,
                    "skipped_class_count": skipped_class_count,
                    "message": "多后端预标注完成",
                }
            )

        except Exception as e:
            self.finished.emit(
                {
                    "ok": False,
                    "total": total,
                    "success_count": success_count,
                    "error_count": error_count,
                    "skipped_class_count": skipped_class_count,
                    "message": str(e),
                }
            )
