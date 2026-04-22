from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
)


class TrainLogDialog(QDialog):
    stop_requested = Signal()
    sync_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("训练日志面板")
        self.resize(980, 720)

        self.summary_label = QLabel("训练尚未开始")
        self.summary_label.setWordWrap(True)

        self.status_label = QLabel("状态：空闲")

        self.log_edit = QTextEdit()
        self.log_edit.setReadOnly(True)

        self.stop_btn = QPushButton("停止训练")
        self.sync_btn = QPushButton("同步 best/last 到项目模型")
        self.close_btn = QPushButton("关闭")

        self.stop_btn.clicked.connect(self.stop_requested.emit)
        self.sync_btn.clicked.connect(self.sync_requested.emit)
        self.close_btn.clicked.connect(self.close)

        btn_layout = QHBoxLayout()
        btn_layout.addWidget(self.stop_btn)
        btn_layout.addWidget(self.sync_btn)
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

    def mark_running(self) -> None:
        self.status_label.setText("状态：训练中")
        self.stop_btn.setEnabled(True)
        self.sync_btn.setEnabled(False)

    def mark_finished(self, ok: bool) -> None:
        self.status_label.setText("状态：训练完成" if ok else "状态：训练失败/中断")
        self.stop_btn.setEnabled(False)
        self.sync_btn.setEnabled(True)

    def mark_idle(self) -> None:
        self.status_label.setText("状态：空闲")
        self.stop_btn.setEnabled(False)
        self.sync_btn.setEnabled(True)

    def clear_log(self) -> None:
        self.log_edit.clear()