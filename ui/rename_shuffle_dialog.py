# -*- coding: utf-8 -*-
from __future__ import annotations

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

from core.preprocess_worker import RenameShuffleParams, RenameShuffleWorker
from core.preprocess_manager import scan_images
from ui.preprocess_log_dialog import PreprocessLogDialog


class RenameShuffleDialog(QDialog):
    """图片批量打乱与重命名窗口。"""

    def __init__(self, parent=None, project_dir: str = "") -> None:
        super().__init__(parent)
        self.project_dir = project_dir or ""
        self.thread = None
        self.worker = None
        self.log_dialog = None

        self.setWindowTitle("图片打乱与重命名")
        self.resize(760, 430)

        self.input_edit = QLineEdit(self)
        self.output_edit = QLineEdit(self)
        self.prefix_edit = QLineEdit("img", self)

        self.recursive_check = QCheckBox("递归扫描图片", self)
        self.copy_txt_check = QCheckBox("同步复制同名 YOLO txt 标签", self)
        self.copy_txt_check.setChecked(True)
        self.keep_ext_check = QCheckBox("保持原图片扩展名", self)
        self.keep_ext_check.setChecked(True)
        self.import_check = QCheckBox("处理完成后导入当前项目 images", self)
        self.import_check.setEnabled(bool(self.project_dir))

        self.start_spin = QSpinBox(self)
        self.start_spin.setRange(0, 100000000)
        self.start_spin.setValue(1)
        self.digits_spin = QSpinBox(self)
        self.digits_spin.setRange(1, 12)
        self.digits_spin.setValue(6)
        self.seed_spin = QSpinBox(self)
        self.seed_spin.setRange(0, 999999999)
        self.seed_spin.setValue(42)

        input_btn = QPushButton("选择输入目录", self)
        output_btn = QPushButton("选择输出目录", self)
        input_btn.clicked.connect(lambda: self.choose_dir(self.input_edit, "选择输入目录"))
        output_btn.clicked.connect(lambda: self.choose_dir(self.output_edit, "选择输出目录"))

        input_row = QHBoxLayout(); input_row.addWidget(self.input_edit, 1); input_row.addWidget(input_btn)
        output_row = QHBoxLayout(); output_row.addWidget(self.output_edit, 1); output_row.addWidget(output_btn)

        form = QFormLayout()
        form.addRow("输入目录：", input_row)
        form.addRow("输出目录：", output_row)
        form.addRow("递归：", self.recursive_check)
        form.addRow("文件名前缀：", self.prefix_edit)
        form.addRow("起始编号：", self.start_spin)
        form.addRow("编号位数：", self.digits_spin)
        form.addRow("随机种子：", self.seed_spin)
        form.addRow("标签处理：", self.copy_txt_check)
        form.addRow("扩展名：", self.keep_ext_check)
        form.addRow("导入项目：", self.import_check)

        self.estimate_btn = QPushButton("预估输出", self)
        self.start_btn = QPushButton("开始处理", self)
        self.close_btn = QPushButton("关闭", self)
        self.estimate_btn.clicked.connect(self.estimate_task)
        self.start_btn.clicked.connect(self.start_task)
        self.close_btn.clicked.connect(self.close)
        btns = QHBoxLayout(); btns.addStretch(1); btns.addWidget(self.estimate_btn); btns.addWidget(self.start_btn); btns.addWidget(self.close_btn)

        root = QVBoxLayout(self)
        root.addWidget(QLabel("将图片随机打乱后复制到输出目录，并按 img_000001 形式重命名。", self))
        root.addLayout(form)
        root.addStretch(1)
        root.addLayout(btns)


    def estimate_task(self) -> None:
        input_dir = self.input_edit.text().strip()
        if not input_dir:
            QMessageBox.warning(self, "提示", "请先选择输入目录")
            return
        try:
            images = scan_images(input_dir, recursive=self.recursive_check.isChecked())
            txt_count = sum(1 for img in images if img.with_suffix(".txt").exists())
            QMessageBox.information(
                self,
                "预估输出",
                "\n".join([
                    f"扫描到图片：{len(images)} 张",
                    f"检测到同名 YOLO txt：{txt_count} 个",
                    f"预计输出图片：{len(images)} 张",
                    f"递归扫描：{self.recursive_check.isChecked()}",
                    f"同步复制txt：{self.copy_txt_check.isChecked()}",
                    f"命名范围：{self.prefix_edit.text().strip()}_{self.start_spin.value():0{self.digits_spin.value()}d} 起",
                ]),
            )
        except Exception as e:
            QMessageBox.critical(self, "预估失败", str(e))
    def choose_dir(self, edit: QLineEdit, title: str) -> None:
        path = QFileDialog.getExistingDirectory(self, title)
        if path:
            edit.setText(path)

    def validate(self) -> bool:
        if not self.input_edit.text().strip():
            QMessageBox.warning(self, "提示", "请选择输入目录")
            return False
        if not self.output_edit.text().strip():
            QMessageBox.warning(self, "提示", "请选择输出目录")
            return False
        if not self.prefix_edit.text().strip():
            QMessageBox.warning(self, "提示", "请输入文件名前缀")
            return False
        return True

    def start_task(self) -> None:
        if not self.validate():
            return
        params = RenameShuffleParams(
            input_dir=self.input_edit.text().strip(),
            output_dir=self.output_edit.text().strip(),
            recursive=self.recursive_check.isChecked(),
            prefix=self.prefix_edit.text().strip(),
            start_index=self.start_spin.value(),
            digits=self.digits_spin.value(),
            seed=self.seed_spin.value(),
            copy_txt_label=self.copy_txt_check.isChecked(),
            keep_ext=self.keep_ext_check.isChecked(),
            import_to_project=self.import_check.isChecked(),
            project_dir=self.project_dir,
        )
        self.run_worker(RenameShuffleWorker(params), "图片打乱重命名日志")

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
            self.log_dialog.set_progress(100, 100, "完成" if ok else "结束")
            self.log_dialog.mark_finished(ok)
        QMessageBox.information(self, "完成" if ok else "结束", message)
