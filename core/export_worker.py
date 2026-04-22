from __future__ import annotations

import traceback
from typing import Any

from PySide6.QtCore import QObject, Signal

from core.export_manager import ExportManager


class ExportWorker(QObject):
    log = Signal(str)
    finished = Signal(dict)
    error = Signal(str)

    def __init__(
        self,
        model_path: str,
        export_format: str,
        output_dir: str,
        imgsz: int = 640,
        device: str = "cpu",
        half: bool = False,
        int8: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.model_path = str(model_path).strip()
        self.export_format = str(export_format).strip().lower()
        self.output_dir = str(output_dir).strip()
        self.imgsz = int(imgsz)
        self.device = str(device).strip() or "cpu"
        self.half = bool(half)
        self.int8 = bool(int8)

    def run(self) -> None:
        try:
            self.log.emit(f"[INFO] model_path: {self.model_path}")
            self.log.emit(f"[INFO] format: {self.export_format}")
            self.log.emit(f"[INFO] output_dir: {self.output_dir}")
            self.log.emit(
                f"[INFO] imgsz: {self.imgsz}, device: {self.device}, half: {self.half}, int8: {self.int8}"
            )
            self.log.emit("[INFO] 开始执行 ExportManager.export_model(...)")

            result = ExportManager.export_model(
                model_path=self.model_path,
                export_format=self.export_format,
                output_dir=self.output_dir,
                imgsz=self.imgsz,
                device=self.device,
                half=self.half,
                int8=self.int8,
            )

            self.log.emit("[INFO] ExportManager.export_model(...) 执行完成")
            self.log.emit(f"[INFO] resolved_device: {result.get('resolved_device', '')}")
            self.log.emit(f"[INFO] actual_result_path: {result.get('actual_result_path', '')}")
            self.log.emit(f"[INFO] copied_to: {result.get('result_path', '')}")
            self.log.emit(f"[INFO] message: {result.get('message', '')}")

            self.finished.emit(result)

        except Exception as e:
            err_text = f"{e}\n\n{traceback.format_exc()}"
            self.log.emit(f"[ERROR] {err_text}")
            self.error.emit(str(e))
            self.finished.emit(
                {
                    "ok": False,
                    "model_path": self.model_path,
                    "format": self.export_format,
                    "output_dir": self.output_dir,
                    "result_path": "",
                    "actual_result_path": "",
                    "resolved_device": "",
                    "message": str(e),
                }
            )