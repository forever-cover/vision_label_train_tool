from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)


class ImportYoloDatasetLogDialog(QDialog):
    """
    导入现有 YOLO 数据集 进度/日志对话框
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("导入 YOLO 数据集")
        self.resize(760, 520)
        self._init_ui()

    def _init_ui(self) -> None:
        root_layout = QVBoxLayout(self)

        self.summary_label = QLabel("准备开始导入...")
        self.summary_label.setWordWrap(True)
        self.summary_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)

        self.progress_label = QLabel("进度：0 / 0")
        self.progress_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)

        self.status_label = QLabel("状态：等待开始")
        self.status_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        self.log_edit = QPlainTextEdit()
        self.log_edit.setReadOnly(True)
        self.log_edit.setPlaceholderText("导入日志将在这里显示...")

        bottom_row = QHBoxLayout()
        bottom_row.addStretch()

        self.close_button = QPushButton("关闭")
        self.close_button.clicked.connect(self.accept)
        bottom_row.addWidget(self.close_button)

        root_layout.addWidget(self.summary_label)
        root_layout.addSpacing(4)
        root_layout.addWidget(self.progress_label)
        root_layout.addWidget(self.progress_bar)
        root_layout.addWidget(self.status_label)
        root_layout.addWidget(self.log_edit, 1)
        root_layout.addLayout(bottom_row)

    def clear_log(self) -> None:
        self.log_edit.clear()
        self.progress_label.setText("进度：0 / 0")
        self.progress_bar.setValue(0)
        self.status_label.setText("状态：等待开始")
        self.summary_label.setText("准备开始导入...")

    def set_summary(self, text: str) -> None:
        self.summary_label.setText(text or "")

    def append_log(self, text: str) -> None:
        if not text:
            return
        self.log_edit.appendPlainText(text.rstrip("\n"))

    def update_progress(self, current: int, total: int, message: str = "") -> None:
        current = max(0, int(current))
        total = max(0, int(total))

        self.progress_label.setText(f"进度：{current} / {total}")

        if total > 0:
            percent = int(current * 100 / total)
        else:
            percent = 0
        percent = max(0, min(100, percent))
        self.progress_bar.setValue(percent)

        if message:
            self.status_label.setText(f"状态：{message}")
        else:
            self.status_label.setText("状态：处理中")

    def mark_running(self) -> None:
        self.status_label.setText("状态：正在导入")
        self.close_button.setEnabled(False)

    def mark_finished(self, ok: bool) -> None:
        if ok:
            self.status_label.setText("状态：导入完成")
            if self.progress_bar.value() < 100:
                self.progress_bar.setValue(100)
        else:
            self.status_label.setText("状态：导入失败")
        self.close_button.setEnabled(True)