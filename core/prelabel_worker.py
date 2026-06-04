from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal

from core.backend_utils import infer_backend_type_from_model_path
from core.model_backends.backend_factory import BackendFactory


class PrelabelWorker(QObject):
    progress = Signal(int, int, str)
    image_done = Signal(str, object)
    error = Signal(str, str)
    log = Signal(str)
    finished = Signal(object)

    def __init__(
        self,
        image_paths: list[str],
        model_path: str,
        project_class_names: list[str],
        conf: float = 0.25,
        iou: float = 0.45,
        backend_type: str | None = None,
        backend_kwargs: dict[str, Any] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.image_paths = [str(x) for x in image_paths]
        self.model_path = str(model_path).strip()
        self.project_class_names = [str(x) for x in project_class_names]
        self.conf = float(conf)
        self.iou = float(iou)
        self.backend_type = str(backend_type).strip() if backend_type else ""
        self.backend_kwargs = backend_kwargs or {}
        self._is_cancelled = False

    def cancel(self) -> None:
        self._is_cancelled = True

    def _resolve_backend_type(self) -> str:
        if self.backend_type:
            return self.backend_type
        return infer_backend_type_from_model_path(self.model_path)

    def _build_name_to_project_id_map(self) -> dict[str, int]:
        mapping: dict[str, int] = {}
        for idx, name in enumerate(self.project_class_names):
            raw_name = str(name)
            norm_name = raw_name.strip().lower()

            if raw_name not in mapping:
                mapping[raw_name] = idx
            if norm_name not in mapping:
                mapping[norm_name] = idx

        return mapping

    def _match_project_class_id(self, class_name: str, name_to_project_id: dict[str, int]) -> int | None:
        raw_name = str(class_name)
        norm_name = raw_name.strip().lower()

        if raw_name in name_to_project_id:
            return int(name_to_project_id[raw_name])
        if norm_name in name_to_project_id:
            return int(name_to_project_id[norm_name])
        return None

    def _convert_predictions_to_boxes(
        self,
        preds: list[dict[str, Any]],
        name_to_project_id: dict[str, int],
    ) -> tuple[list[dict[str, Any]], int]:
        yolo_boxes: list[dict[str, Any]] = []
        skipped_class_count = 0

        for pred in preds:
            class_name = str(pred.get("class_name", ""))
            project_class_id = self._match_project_class_id(class_name, name_to_project_id)

            if project_class_id is None:
                skipped_class_count += 1
                continue

            x1 = int(pred.get("x1", 0))
            y1 = int(pred.get("y1", 0))
            x2 = int(pred.get("x2", 0))
            y2 = int(pred.get("y2", 0))

            if x2 < x1:
                x1, x2 = x2, x1
            if y2 < y1:
                y1, y2 = y2, y1

            yolo_boxes.append(
                {
                    "x1": int(x1),
                    "y1": int(y1),
                    "x2": int(x2),
                    "y2": int(y2),
                    "class_id": int(project_class_id),
                    "source": "auto",
                    "confidence": float(pred.get("confidence", 0.0)),
                }
            )

        return yolo_boxes, skipped_class_count

    def run(self) -> None:
        total = len(self.image_paths)
        success_count = 0
        error_count = 0
        skipped_class_count = 0

        if total <= 0:
            self.finished.emit(
                {
                    "ok": True,
                    "total": 0,
                    "success_count": 0,
                    "error_count": 0,
                    "skipped_class_count": 0,
                    "message": "没有需要预标注的图片",
                }
            )
            return

        try:
            self.log.emit(f"[预标注] 已选中 {total} 张图片，准备启动模型预标注。")
            self.log.emit(f"[预标注] 模型路径：{self.model_path}")
            self.log.emit(f"[预标注] 参数：conf={self.conf:.2f}, iou={self.iou:.2f}")

            backend_type = self._resolve_backend_type()
            self.log.emit(f"[预标注] 后端类型：{backend_type}")
            self.log.emit("[预标注] 正在创建模型后端...")

            backend = BackendFactory.create_detection_backend(
                backend_type=backend_type,
                model_path=self.model_path,
                class_names=None,
                **self.backend_kwargs,
            )

            self.log.emit("[预标注] 正在加载模型，请稍等。首次加载 PyTorch / Ultralytics / CUDA 可能较慢...")
            backend.load()
            self.log.emit("[预标注] 模型加载完成，开始执行图片推理...")

            name_to_project_id = self._build_name_to_project_id_map()

            for idx, image_path in enumerate(self.image_paths, start=1):
                if self._is_cancelled:
                    self.finished.emit(
                        {
                            "ok": False,
                            "total": total,
                            "success_count": success_count,
                            "error_count": error_count,
                            "skipped_class_count": skipped_class_count,
                            "message": "预标注已取消",
                        }
                    )
                    return

                image_name = Path(image_path).name
                self.progress.emit(idx, total, image_name)

                try:
                    if idx == 1 or idx == total or idx % 20 == 0:
                        self.log.emit(f"[预标注] 正在推理：{idx}/{total} - {image_name}")

                    preds = backend.predict(
                        image_path=image_path,
                        conf=self.conf,
                        iou=self.iou,
                    )

                    yolo_boxes, skipped_count = self._convert_predictions_to_boxes(
                        preds=preds,
                        name_to_project_id=name_to_project_id,
                    )
                    skipped_class_count += skipped_count

                    self.image_done.emit(image_name, yolo_boxes)
                    success_count += 1

                except Exception as e:
                    error_count += 1
                    self.error.emit(image_name, str(e))

            self.log.emit(
                f"[预标注] 处理完成：总数={total}，成功={success_count}，失败={error_count}，未匹配类别跳过={skipped_class_count}"
            )
            self.finished.emit(
                {
                    "ok": True,
                    "total": total,
                    "success_count": success_count,
                    "error_count": error_count,
                    "skipped_class_count": skipped_class_count,
                    "message": f"预标注完成，后端类型: {backend_type}",
                }
            )

        except Exception as e:
            self.log.emit(f"[预标注] 失败：{e}")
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