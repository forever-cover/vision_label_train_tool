from __future__ import annotations

from typing import Any

from PySide6.QtCore import QObject, Signal

from core.dataset_manager import DatasetManager


class ImportYoloDatasetWorker(QObject):
    """
    后台导入 YOLO 数据集 worker

    信号说明：
    - progress(current, total, message): 进度更新
    - log(text): 文本日志
    - error(message): 导入过程中出现异常
    - finished(result): 导入完成，返回结果 dict
    """

    progress = Signal(int, int, str)
    log = Signal(str)
    error = Signal(str)
    finished = Signal(dict)

    def __init__(
        self,
        dataset_manager: DatasetManager,
        dataset_root: str,
        import_train: bool = True,
        import_val: bool = True,
        overwrite_class_names: bool = False,
    ) -> None:
        super().__init__()
        self.dataset_manager = dataset_manager
        self.dataset_root = dataset_root
        self.import_train = import_train
        self.import_val = import_val
        self.overwrite_class_names = overwrite_class_names

    def _on_progress(self, current: int, total: int, message: str) -> None:
        self.progress.emit(int(current), int(total), str(message))
        self.log.emit(f"[{current}/{total}] {message}")

    def run(self) -> None:
        try:
            self.log.emit("开始导入现有 YOLO 数据集...")
            self.log.emit(f"数据集根目录: {self.dataset_root}")
            self.log.emit(f"导入 train: {self.import_train}")
            self.log.emit(f"导入 val: {self.import_val}")
            self.log.emit(f"覆盖当前类别: {self.overwrite_class_names}")

            result: dict[str, Any] = self.dataset_manager.import_existing_yolo_dataset(
                dataset_root=self.dataset_root,
                import_train=self.import_train,
                import_val=self.import_val,
                overwrite_class_names=self.overwrite_class_names,
                progress_callback=self._on_progress,
            )

            self.log.emit("YOLO 数据集导入完成。")
            self.finished.emit(result)

        except Exception as e:
            self.error.emit(str(e))
            self.finished.emit(
                {
                    "ok": False,
                    "message": str(e),
                }
            )