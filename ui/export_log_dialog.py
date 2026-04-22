from __future__ import annotations

from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
)


class ExportLogDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("模型导出日志")
        self.resize(980, 720)

        self.summary_label = QLabel("导出尚未开始")
        self.summary_label.setWordWrap(True)

        self.status_label = QLabel("状态：空闲")

        self.log_edit = QTextEdit()
        self.log_edit.setReadOnly(True)

        self.close_btn = QPushButton("关闭")
        self.close_btn.clicked.connect(self.close)

        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        btn_layout.addWidget(self.close_btn)

        layout = QVBoxLayout(self)
        layout.addWidget(self.summary_label)
        layout.addWidget(self.status_label)
        layout.addWidget(self.log_edit, 1)
        layout.addLayout(btn_layout)

        self.mark_idle()

    def set_summary(self, text: str) -> None:
        self.summary_label.setText(text)

    def append_log(self, text: str) -> None:
        if not text:
            return
        self.log_edit.moveCursor(QTextCursor.End)
        self.log_edit.insertPlainText(text)
        self.log_edit.moveCursor(QTextCursor.End)

    def clear_log(self) -> None:
        self.log_edit.clear()

    def mark_running(self) -> None:
        self.status_label.setText("状态：导出中")
        self.close_btn.setEnabled(False)

    def mark_finished(self, ok: bool) -> None:
        self.status_label.setText("状态：导出完成" if ok else "状态：导出失败")
        self.close_btn.setEnabled(True)

    def mark_idle(self) -> None:
        self.status_label.setText("状态：空闲")
        self.close_btn.setEnabled(True)
