# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
from typing import List

from PySide6.QtCore import QThread
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from core.preprocess_worker import DatasetCheckParams, DatasetCheckWorker
from ui.preprocess_log_dialog import PreprocessLogDialog


class DatasetCheckDialog(QDialog):
    """数据集质量检查窗口。"""

    def __init__(self, parent=None, project_dir: str = "", class_names: List[str] | None = None) -> None:
        super().__init__(parent)
        self.project_dir = project_dir or ""
        self.class_names = list(class_names or [])
        self.thread = None
        self.worker = None
        self.log_dialog = None

        self.setWindowTitle("数据集质量检查")
        self.resize(780, 420)

        self.input_edit = QLineEdit(self)
        self.report_edit = QLineEdit(self)
        self.recursive_check = QCheckBox("递归扫描图片和标签", self)
        self.recursive_check.setChecked(True)
        self.allow_empty_check = QCheckBox("允许空 txt 标签文件", self)
        self.allow_empty_check.setChecked(True)

        self.class_count_spin = QSpinBox(self)
        self.class_count_spin.setRange(0, 10000)
        self.class_count_spin.setValue(len(self.class_names))
        self.class_count_spin.setToolTip("0 表示不检查类别 ID 越界；非 0 时检查 class_id 是否小于类别数。")

        input_btn = QPushButton("选择数据目录", self)
        report_btn = QPushButton("选择报告目录", self)
        current_images_btn = QPushButton("使用当前项目 images", self)
        input_btn.clicked.connect(lambda: self.choose_dir(self.input_edit, "选择数据目录"))
        report_btn.clicked.connect(lambda: self.choose_dir(self.report_edit, "选择报告目录"))
        current_images_btn.clicked.connect(self.use_project_images)
        current_images_btn.setEnabled(bool(self.project_dir))

        input_row = QHBoxLayout()
        input_row.addWidget(self.input_edit, 1)
        input_row.addWidget(input_btn)
        input_row.addWidget(current_images_btn)

        report_row = QHBoxLayout()
        report_row.addWidget(self.report_edit, 1)
        report_row.addWidget(report_btn)

        form = QFormLayout()
        form.addRow("数据目录：", input_row)
        form.addRow("报告目录：", report_row)
        form.addRow("扫描：", self.recursive_check)
        form.addRow("空标签：", self.allow_empty_check)
        form.addRow("类别数量：", self.class_count_spin)

        self.start_btn = QPushButton("开始检查", self)
        self.close_btn = QPushButton("关闭", self)
        self.start_btn.clicked.connect(self.start_task)
        self.close_btn.clicked.connect(self.close)

        btns = QHBoxLayout()
        btns.addStretch(1)
        btns.addWidget(self.start_btn)
        btns.addWidget(self.close_btn)

        tip = QLabel(
            "检查内容：图片是否损坏、图片/标签是否一一对应、YOLO格式是否正确、类别ID是否越界、坐标是否异常、类别数量和图片尺寸分布。",
            self,
        )
        tip.setWordWrap(True)

        root = QVBoxLayout(self)
        root.addWidget(tip)
        root.addLayout(form)
        root.addStretch(1)
        root.addLayout(btns)

        if self.project_dir:
            self.input_edit.setText(str(Path(self.project_dir) / "images"))
            self.report_edit.setText(str(Path(self.project_dir) / "dataset_check_report"))

    def use_project_images(self) -> None:
        if self.project_dir:
            self.input_edit.setText(str(Path(self.project_dir) / "images"))
            self.report_edit.setText(str(Path(self.project_dir) / "dataset_check_report"))

    def choose_dir(self, edit: QLineEdit, title: str) -> None:
        path = QFileDialog.getExistingDirectory(self, title)
        if path:
            edit.setText(path)

    def validate(self) -> bool:
        if not self.input_edit.text().strip():
            QMessageBox.warning(self, "提示", "请选择数据目录")
            return False
        return True

    def start_task(self) -> None:
        if not self.validate():
            return
        params = DatasetCheckParams(
            input_dir=self.input_edit.text().strip(),
            recursive=self.recursive_check.isChecked(),
            class_names=self.class_names,
            class_count=self.class_count_spin.value(),
            report_dir=self.report_edit.text().strip(),
            allow_empty_txt=self.allow_empty_check.isChecked(),
        )
        self.run_worker(DatasetCheckWorker(params), "数据集质量检查日志")

    def run_worker(self, worker, title: str) -> None:
        self.start_btn.setEnabled(False)
        self.thread = QThread(self)
        self.worker = worker
        self.worker.moveToThread(self.thread)
        self.log_dialog = PreprocessLogDialog(self, title=title)
        self.log_dialog.mark_running()
        self.worker.log.connect(self.log_dialog.append_log)
        self.worker.progress.connect(self.log_dialog.set_progress)
        self.worker.error.connect(lambda msg: self.log_dialog.append_log(f"[异常] {msg}"))
        self.worker.finished.connect(self.on_finished)
        self.log_dialog.cancel_requested.connect(self._request_cancel_task)
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.finished.connect(self._on_thread_finished)
        self.thread.start()
        self.log_dialog.show()

    def _is_task_running(self) -> bool:
        return self.thread is not None and self.thread.isRunning()

    def _request_cancel_task(self) -> None:
        if self.worker is not None:
            try:
                self.worker.cancel()
            except RuntimeError:
                pass
            except Exception as e:
                if self.log_dialog is not None:
                    self.log_dialog.append_log(f"[WARN] 发送取消请求失败：{e}")

    def _on_thread_finished(self) -> None:
        self.thread = None
        self.worker = None

    def closeEvent(self, event) -> None:
        if self._is_task_running():
            reply = QMessageBox.question(
                self,
                "任务仍在运行",
                "当前预处理任务仍在运行。\n\n是否取消任务并等待安全退出？",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply == QMessageBox.Yes:
                self._request_cancel_task()
                if self.log_dialog is not None:
                    self.log_dialog.append_log("[INFO] 已发送取消请求，任务结束前暂不关闭参数窗口。")
            event.ignore()
            return
        super().closeEvent(event)

    def on_finished(self, ok: bool, message: str, outputs: list) -> None:
        self.start_btn.setEnabled(True)
        if self.log_dialog:
            self.log_dialog.append_log(message)
            if outputs:
                self.log_dialog.append_log("\n输出文件：")
                for p in outputs:
                    self.log_dialog.append_log(str(p))
            self.log_dialog.set_progress(100, 100, "完成" if ok else "结束")
            self.log_dialog.mark_finished(ok)
        QMessageBox.information(self, "完成" if ok else "结束", message)
