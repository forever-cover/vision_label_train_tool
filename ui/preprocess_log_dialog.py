# -*- coding: utf-8 -*-
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QProgressBar,
    QVBoxLayout,
)


class PreprocessLogDialog(QDialog):
    """数据处理统一日志窗口。

    关键逻辑：
    1. 任务运行中，点击右上角 X 不会直接关闭窗口；
    2. 用户确认取消后，只发送 cancel_requested 信号；
    3. 等后台 worker 安全退出并调用 mark_finished 后，窗口才允许关闭；
    4. 避免“日志窗口关了，但后台线程还在跑”，从而导致退出主软件时卡死。
    """

    cancel_requested = Signal()

    def __init__(self, parent=None, title: str = "数据处理日志") -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(760, 520)

        self.is_running = False
        self._cancel_sent = False
        self._allow_close = True

        self.text = QPlainTextEdit(self)
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)

        self.progress = QProgressBar(self)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)

        self.cancel_button = QPushButton("取消任务", self)
        self.close_button = QPushButton("关闭", self)
        self.cancel_button.clicked.connect(self.request_cancel)
        self.close_button.clicked.connect(self.close)

        btn_layout = QHBoxLayout()
        btn_layout.addStretch(1)
        btn_layout.addWidget(self.cancel_button)
        btn_layout.addWidget(self.close_button)

        root = QVBoxLayout(self)
        root.addWidget(self.text, 1)
        root.addWidget(self.progress)
        root.addLayout(btn_layout)

        self.mark_finished(True)

    def mark_running(self) -> None:
        self.is_running = True
        self._cancel_sent = False
        self._allow_close = False
        self.cancel_button.setEnabled(True)
        self.close_button.setEnabled(True)

    def mark_finished(self, ok: bool = True) -> None:
        self.is_running = False
        self._allow_close = True
        self.cancel_button.setEnabled(False)
        self.close_button.setEnabled(True)
        if ok:
            self.progress.setValue(100)

    def append_log(self, msg: str) -> None:
        self.text.appendPlainText(str(msg))
        bar = self.text.verticalScrollBar()
        bar.setValue(bar.maximum())

    def set_progress(self, current: int, total: int, name: str = "") -> None:
        if total <= 0:
            self.progress.setValue(0)
            return
        value = int(current * 100 / total)
        self.progress.setValue(max(0, min(100, value)))
        if name:
            self.progress.setFormat(f"{current}/{total} - {name}")
        else:
            self.progress.setFormat(f"{current}/{total}")

    def request_cancel(self) -> None:
        if not self.is_running:
            return
        if self._cancel_sent:
            self.append_log("[INFO] 已发送取消请求，正在等待后台任务安全退出，请勿重复点击。")
            return
        self._cancel_sent = True
        self.cancel_button.setEnabled(False)
        self.append_log("[INFO] 用户请求取消任务，正在等待当前处理步骤结束...")
        self.cancel_requested.emit()

    def closeEvent(self, event) -> None:
        if self.is_running and not self._allow_close:
            reply = QMessageBox.question(
                self,
                "任务仍在运行",
                "当前预处理任务仍在运行。\n\n是否取消任务并等待安全退出？",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply == QMessageBox.Yes:
                self.request_cancel()
            event.ignore()
            return
        super().closeEvent(event)
