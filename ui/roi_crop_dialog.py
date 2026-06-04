# -*- coding: utf-8 -*-
from __future__ import annotations

from PySide6.QtCore import QThread
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QDoubleSpinBox,
    QVBoxLayout,
)

from core.preprocess_worker import RoiCropParams, RoiCropWorker
from core.preprocess_manager import scan_images
from ui.preprocess_log_dialog import PreprocessLogDialog


class RoiCropDialog(QDialog):
    """ROI 批量裁剪图片窗口。"""

    def __init__(self, parent=None, project_dir: str = "") -> None:
        super().__init__(parent)
        self.project_dir = project_dir or ""
        self.thread = None
        self.worker = None
        self.log_dialog = None

        self.setWindowTitle("ROI 批量裁剪图片")
        self.resize(820, 560)

        self.input_edit = QLineEdit(self)
        self.roi_edit = QLineEdit(self)
        self.output_edit = QLineEdit(self)
        self.recursive_check = QCheckBox("递归扫描图片（包含下级子文件夹）", self)
        self.recursive_check.setChecked(True)
        self.recursive_check.setToolTip("开启后会扫描图片目录下所有子文件夹中的图片。")
        self.scale_check = QCheckBox("图片尺寸与 ROI 基准不一致时按比例缩放 ROI", self)
        self.scale_check.setChecked(True)
        self.import_check = QCheckBox("处理完成后导入当前项目 images", self)
        self.import_check.setEnabled(bool(self.project_dir))

        self.convert_label_check = QCheckBox("同步转换同名 YOLO txt 标签", self)
        self.convert_label_check.setChecked(True)
        self.convert_label_check.setToolTip("裁剪图片后，将原图 YOLO 坐标同步映射到裁剪图坐标。")
        self.convert_label_check.stateChanged.connect(self.update_label_fields)

        self.visible_ratio_spin = QDoubleSpinBox(self)
        self.visible_ratio_spin.setRange(0.0, 1.0)
        self.visible_ratio_spin.setDecimals(2)
        self.visible_ratio_spin.setSingleStep(0.05)
        self.visible_ratio_spin.setValue(0.20)
        self.visible_ratio_spin.setToolTip("原标注框与 ROI 的重叠面积 / 原标注框面积，低于该比例则丢弃该框。")

        self.format_combo = QComboBox(self)
        self.format_combo.addItems(["jpg", "png", "bmp"])
        self.format_combo.currentIndexChanged.connect(self.update_label_fields)
        self.jpg_quality_spin = QSpinBox(self)
        self.jpg_quality_spin.setRange(1, 100)
        self.jpg_quality_spin.setValue(95)
        self.jpg_quality_label = QLabel("JPG质量：", self)
        self.visible_ratio_label = QLabel("标签最小保留比例：", self)

        input_btn = QPushButton("选择图片目录", self)
        roi_btn = QPushButton("选择 ROI 文件", self)
        output_btn = QPushButton("选择输出目录", self)
        input_btn.clicked.connect(lambda: self.choose_dir(self.input_edit, "选择图片目录"))
        output_btn.clicked.connect(lambda: self.choose_dir(self.output_edit, "选择输出目录"))
        roi_btn.clicked.connect(self.choose_roi)

        input_row = QHBoxLayout(); input_row.addWidget(self.input_edit, 1); input_row.addWidget(input_btn)
        roi_row = QHBoxLayout(); roi_row.addWidget(self.roi_edit, 1); roi_row.addWidget(roi_btn)
        output_row = QHBoxLayout(); output_row.addWidget(self.output_edit, 1); output_row.addWidget(output_btn)

        source_form = QFormLayout()
        source_form.addRow("图片目录：", input_row)
        source_form.addRow("ROI文件：", roi_row)
        source_form.addRow("输出目录：", output_row)
        source_form.addRow("扫描：", self.recursive_check)
        source_form.addRow("尺寸不一致：", self.scale_check)

        label_form = QFormLayout()
        label_form.addRow("标签处理：", self.convert_label_check)
        label_form.addRow(self.visible_ratio_label, self.visible_ratio_spin)

        output_form = QFormLayout()
        output_form.addRow("输出格式：", self.format_combo)
        output_form.addRow(self.jpg_quality_label, self.jpg_quality_spin)
        output_form.addRow("导入项目：", self.import_check)

        source_group = QGroupBox("1. 裁剪输入", self)
        source_group.setLayout(source_form)
        label_group = QGroupBox("2. 标签同步（可选）", self)
        label_group.setLayout(label_form)
        output_group = QGroupBox("3. 保存设置", self)
        output_group.setLayout(output_form)

        self.estimate_btn = QPushButton("预估输出", self)
        self.start_btn = QPushButton("开始裁剪", self)
        self.close_btn = QPushButton("关闭", self)
        self.estimate_btn.clicked.connect(self.estimate_task)
        self.start_btn.clicked.connect(self.start_task)
        self.close_btn.clicked.connect(self.close)
        btns = QHBoxLayout(); btns.addStretch(1); btns.addWidget(self.estimate_btn); btns.addWidget(self.start_btn); btns.addWidget(self.close_btn)

        root = QVBoxLayout(self)
        root.addWidget(QLabel("根据 roi.json 对图片进行批量裁剪；支持递归扫描和 YOLO 标签坐标同步转换。", self))
        root.addWidget(source_group)
        root.addWidget(label_group)
        root.addWidget(output_group)
        root.addStretch(1)
        root.addLayout(btns)
        self.update_label_fields()


    def estimate_task(self) -> None:
        input_dir = self.input_edit.text().strip()
        if not input_dir:
            QMessageBox.warning(self, "提示", "请先选择图片目录")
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
                    f"预计裁剪输出：约 {len(images)} 张",
                    f"递归扫描：{self.recursive_check.isChecked()}",
                    f"标签同步：{self.convert_label_check.isChecked()}",
                    "",
                    "实际输出数量可能因图片损坏、ROI为空或写入失败而减少。",
                ]),
            )
        except Exception as e:
            QMessageBox.critical(self, "预估失败", str(e))
    def update_label_fields(self) -> None:
        enabled = self.convert_label_check.isChecked()
        self.visible_ratio_label.setEnabled(enabled)
        self.visible_ratio_spin.setEnabled(enabled)
        jpg_enabled = self.format_combo.currentText().lower() == "jpg"
        self.jpg_quality_label.setEnabled(jpg_enabled)
        self.jpg_quality_spin.setEnabled(jpg_enabled)

    def choose_dir(self, edit: QLineEdit, title: str) -> None:
        path = QFileDialog.getExistingDirectory(self, title)
        if path:
            edit.setText(path)

    def choose_roi(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择 ROI 文件", "", "JSON Files (*.json);;All Files (*)")
        if path:
            self.roi_edit.setText(path)

    def validate(self) -> bool:
        if not self.input_edit.text().strip():
            QMessageBox.warning(self, "提示", "请选择图片输入目录")
            return False
        if not self.roi_edit.text().strip():
            QMessageBox.warning(self, "提示", "请选择 ROI 文件")
            return False
        if not self.output_edit.text().strip():
            QMessageBox.warning(self, "提示", "请选择输出目录")
            return False
        return True

    def start_task(self) -> None:
        if not self.validate():
            return
        params = RoiCropParams(
            input_dir=self.input_edit.text().strip(),
            roi_path=self.roi_edit.text().strip(),
            output_dir=self.output_edit.text().strip(),
            recursive=self.recursive_check.isChecked(),
            scale_if_size_diff=self.scale_check.isChecked(),
            image_format=self.format_combo.currentText(),
            jpg_quality=self.jpg_quality_spin.value(),
            convert_yolo_labels=self.convert_label_check.isChecked(),
            min_label_visible_ratio=self.visible_ratio_spin.value(),
            import_to_project=self.import_check.isChecked(),
            project_dir=self.project_dir,
        )
        self.run_worker(RoiCropWorker(params), "ROI 批量裁剪日志")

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
