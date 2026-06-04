# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
import cv2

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

from core.preprocess_worker import VideoExtractParams, VideoExtractWorker
from core.preprocess_manager import scan_videos
from ui.preprocess_log_dialog import PreprocessLogDialog


class VideoExtractDialog(QDialog):
    """视频抽帧窗口。"""

    def __init__(self, parent=None, project_dir: str = "") -> None:
        super().__init__(parent)
        self.project_dir = project_dir or ""
        self.thread = None
        self.worker = None
        self.log_dialog = None

        self.setWindowTitle("视频抽帧")
        self.resize(820, 620)

        self.input_edit = QLineEdit(self)
        self.output_edit = QLineEdit(self)
        self.recursive_check = QCheckBox("递归扫描视频文件夹", self)
        self.subdir_check = QCheckBox("按视频名创建子文件夹", self)
        self.subdir_check.setChecked(True)
        self.import_check = QCheckBox("处理完成后导入当前项目 images", self)
        self.import_check.setEnabled(bool(self.project_dir))

        self.mode_combo = QComboBox(self)
        self.mode_combo.addItem("每 N 帧抽一张", "frame_interval")
        self.mode_combo.addItem("每 N 秒抽一张", "second_interval")
        self.mode_combo.currentIndexChanged.connect(self.update_mode_fields)

        self.frame_interval_spin = QSpinBox(self)
        self.frame_interval_spin.setRange(1, 100000)
        self.frame_interval_spin.setValue(30)

        self.second_interval_spin = QDoubleSpinBox(self)
        self.second_interval_spin.setRange(0.01, 3600.0)
        self.second_interval_spin.setDecimals(2)
        self.second_interval_spin.setValue(1.0)

        self.start_sec_spin = QDoubleSpinBox(self)
        self.start_sec_spin.setRange(0.0, 999999.0)
        self.start_sec_spin.setDecimals(2)
        self.start_sec_spin.setValue(0.0)

        self.end_sec_spin = QDoubleSpinBox(self)
        self.end_sec_spin.setRange(0.0, 999999.0)
        self.end_sec_spin.setDecimals(2)
        self.end_sec_spin.setValue(0.0)
        self.end_sec_spin.setToolTip("0 表示处理到视频结束")

        self.max_frames_spin = QSpinBox(self)
        self.max_frames_spin.setRange(0, 10000000)
        self.max_frames_spin.setValue(0)
        self.max_frames_spin.setToolTip("0 表示不限制")

        self.format_combo = QComboBox(self)
        self.format_combo.addItems(["jpg", "png", "bmp"])
        self.format_combo.currentIndexChanged.connect(self.update_mode_fields)

        self.jpg_quality_spin = QSpinBox(self)
        self.jpg_quality_spin.setRange(1, 100)
        self.jpg_quality_spin.setValue(95)

        self.blur_filter_check = QCheckBox("启用模糊帧过滤", self)
        self.blur_threshold_spin = QDoubleSpinBox(self)
        self.blur_threshold_spin.setRange(0.0, 10000.0)
        self.blur_threshold_spin.setDecimals(1)
        self.blur_threshold_spin.setValue(80.0)
        self.blur_threshold_spin.setToolTip("Laplacian 方差低于该阈值的帧会被认为模糊并跳过；数值越大，过滤越严格。")
        self.blur_filter_check.stateChanged.connect(self.update_mode_fields)

        self.similar_filter_check = QCheckBox("启用相似帧过滤", self)
        self.similar_threshold_spin = QDoubleSpinBox(self)
        self.similar_threshold_spin.setRange(0.0, 255.0)
        self.similar_threshold_spin.setDecimals(2)
        self.similar_threshold_spin.setValue(4.0)
        self.similar_threshold_spin.setToolTip("当前帧与上一张已保存帧的平均灰度差低于该阈值时跳过；数值越大，过滤越严格。")
        self.similar_filter_check.stateChanged.connect(self.update_mode_fields)

        browse_video_btn = QPushButton("选择单个视频", self)
        browse_folder_btn = QPushButton("选择视频文件夹", self)
        browse_output_btn = QPushButton("选择输出目录", self)
        browse_video_btn.clicked.connect(self.choose_video_file)
        browse_folder_btn.clicked.connect(self.choose_video_folder)
        browse_output_btn.clicked.connect(self.choose_output)

        input_row = QHBoxLayout()
        input_row.addWidget(self.input_edit, 1)
        input_row.addWidget(browse_video_btn)
        input_row.addWidget(browse_folder_btn)

        output_row = QHBoxLayout()
        output_row.addWidget(self.output_edit, 1)
        output_row.addWidget(browse_output_btn)

        self.frame_interval_label = QLabel("帧间隔 N：", self)
        self.second_interval_label = QLabel("秒间隔 N：", self)
        self.jpg_quality_label = QLabel("JPG质量：", self)
        self.blur_threshold_label = QLabel("模糊阈值：", self)
        self.similar_threshold_label = QLabel("相似阈值：", self)

        source_form = QFormLayout()
        source_form.addRow("输入：", input_row)
        source_form.addRow("输出目录：", output_row)
        source_form.addRow("扫描：", self.recursive_check)

        extract_form = QFormLayout()
        extract_form.addRow("抽帧模式：", self.mode_combo)
        extract_form.addRow(self.frame_interval_label, self.frame_interval_spin)
        extract_form.addRow(self.second_interval_label, self.second_interval_spin)
        extract_form.addRow("起始秒：", self.start_sec_spin)
        extract_form.addRow("结束秒：", self.end_sec_spin)
        extract_form.addRow("每视频最多输出：", self.max_frames_spin)

        quality_form = QFormLayout()
        quality_form.addRow("模糊过滤：", self.blur_filter_check)
        quality_form.addRow(self.blur_threshold_label, self.blur_threshold_spin)
        quality_form.addRow("相似过滤：", self.similar_filter_check)
        quality_form.addRow(self.similar_threshold_label, self.similar_threshold_spin)

        output_form = QFormLayout()
        output_form.addRow("图片格式：", self.format_combo)
        output_form.addRow(self.jpg_quality_label, self.jpg_quality_spin)
        output_form.addRow("输出组织：", self.subdir_check)
        output_form.addRow("导入项目：", self.import_check)

        source_group = QGroupBox("1. 输入输出", self)
        source_group.setLayout(source_form)
        extract_group = QGroupBox("2. 抽帧参数", self)
        extract_group.setLayout(extract_form)
        quality_group = QGroupBox("3. 质量过滤（可选）", self)
        quality_group.setLayout(quality_form)
        output_group = QGroupBox("4. 保存设置", self)
        output_group.setLayout(output_form)

        self.estimate_button = QPushButton("预估输出", self)
        self.start_button = QPushButton("开始抽帧", self)
        self.close_button = QPushButton("关闭", self)
        self.estimate_button.clicked.connect(self.estimate_task)
        self.start_button.clicked.connect(self.start_task)
        self.close_button.clicked.connect(self.close)

        btns = QHBoxLayout()
        btns.addStretch(1)
        btns.addWidget(self.estimate_button)
        btns.addWidget(self.start_button)
        btns.addWidget(self.close_button)

        root = QVBoxLayout(self)
        root.addWidget(QLabel("支持单个视频或视频文件夹，格式包括 mp4 / avi / mov / mkv / flv / wmv 等。", self))
        root.addWidget(source_group)
        root.addWidget(extract_group)
        root.addWidget(quality_group)
        root.addWidget(output_group)
        root.addStretch(1)
        root.addLayout(btns)

        self.update_mode_fields()

    def _set_label_and_widget_enabled(self, label: QLabel, widget, enabled: bool, tooltip: str = "") -> None:
        label.setEnabled(enabled)
        widget.setEnabled(enabled)
        if tooltip:
            label.setToolTip(tooltip)
            widget.setToolTip(tooltip)

    def update_mode_fields(self) -> None:
        mode = self.mode_combo.currentData()
        self._set_label_and_widget_enabled(
            self.frame_interval_label,
            self.frame_interval_spin,
            mode == "frame_interval",
            "当前模式生效：每隔多少帧保存一张图片" if mode == "frame_interval" else "当前为按秒抽帧模式，该参数不生效",
        )
        self._set_label_and_widget_enabled(
            self.second_interval_label,
            self.second_interval_spin,
            mode == "second_interval",
            "当前模式生效：每隔多少秒保存一张图片" if mode == "second_interval" else "当前为按帧抽帧模式，该参数不生效",
        )

        jpg_enabled = self.format_combo.currentText().lower() == "jpg"
        self._set_label_and_widget_enabled(self.jpg_quality_label, self.jpg_quality_spin, jpg_enabled, "仅当图片格式为 jpg 时生效")

        blur_enabled = self.blur_filter_check.isChecked()
        self._set_label_and_widget_enabled(self.blur_threshold_label, self.blur_threshold_spin, blur_enabled, "启用模糊帧过滤后生效")

        similar_enabled = self.similar_filter_check.isChecked()
        self._set_label_and_widget_enabled(self.similar_threshold_label, self.similar_threshold_spin, similar_enabled, "启用相似帧过滤后生效")

    def _default_browse_dir(self) -> str:
        current = self.input_edit.text().strip() or self.output_edit.text().strip() or self.project_dir
        if current:
            path = Path(current)
            if path.is_file():
                return str(path.parent)
            if path.exists():
                return str(path)
        return ""


    def estimate_task(self) -> None:
        input_path = self.input_edit.text().strip()
        if not input_path:
            QMessageBox.warning(self, "提示", "请先选择输入视频或视频文件夹")
            return
        try:
            videos = scan_videos(input_path, recursive=self.recursive_check.isChecked())
            if not videos:
                QMessageBox.information(self, "预估结果", "没有找到可处理的视频文件")
                return
            total_est = 0
            details = []
            for video in videos[:100]:
                cap = cv2.VideoCapture(str(video))
                if not cap.isOpened():
                    details.append(f"{video.name}: 打开失败")
                    continue
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                duration = frame_count / fps if fps > 0 else 0
                start_f = max(0, int(round(self.start_sec_spin.value() * fps)))
                end_sec = self.end_sec_spin.value()
                end_f = frame_count - 1 if end_sec <= 0 else min(frame_count - 1, int(round(end_sec * fps)))
                if self.mode_combo.currentData() == "second_interval":
                    step = max(1, int(round(max(0.001, self.second_interval_spin.value()) * fps)))
                else:
                    step = max(1, int(self.frame_interval_spin.value()))
                est = 0 if end_f < start_f else (end_f - start_f) // step + 1
                if self.max_frames_spin.value() > 0:
                    est = min(est, int(self.max_frames_spin.value()))
                total_est += est
                details.append(f"{video.name}: 时长约{duration:.1f}s, 预计{est}张")
                cap.release()
            msg = [f"扫描到视频：{len(videos)} 个", f"预计输出图片：约 {total_est} 张", "", "明细预览："] + details[:20]
            if len(videos) > 20:
                msg.append(f"... 其余 {len(videos)-20} 个视频未展开显示")
            QMessageBox.information(self, "预估输出", "\n".join(msg))
        except Exception as e:
            QMessageBox.critical(self, "预估失败", str(e))
    def choose_video_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择单个视频",
            self._default_browse_dir(),
            "Video Files (*.mp4 *.avi *.mov *.mkv *.flv *.wmv *.m4v *.ts *.mpg *.mpeg);;All Files (*)",
        )
        if path:
            self.input_edit.setText(path)

    def choose_video_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择视频文件夹", self._default_browse_dir())
        if path:
            self.input_edit.setText(path)

    def choose_output(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if path:
            self.output_edit.setText(path)

    def validate(self) -> bool:
        if not self.input_edit.text().strip():
            QMessageBox.warning(self, "提示", "请选择输入视频或视频文件夹")
            return False
        if not self.output_edit.text().strip():
            QMessageBox.warning(self, "提示", "请选择输出目录")
            return False
        return True

    def start_task(self) -> None:
        if not self.validate():
            return

        params = VideoExtractParams(
            input_path=self.input_edit.text().strip(),
            output_dir=self.output_edit.text().strip(),
            recursive=self.recursive_check.isChecked(),
            mode=self.mode_combo.currentData(),
            frame_interval=self.frame_interval_spin.value(),
            second_interval=self.second_interval_spin.value(),
            start_sec=self.start_sec_spin.value(),
            end_sec=self.end_sec_spin.value(),
            max_frames_per_video=self.max_frames_spin.value(),
            image_format=self.format_combo.currentText(),
            jpg_quality=self.jpg_quality_spin.value(),
            make_video_subdir=self.subdir_check.isChecked(),
            enable_blur_filter=self.blur_filter_check.isChecked(),
            blur_threshold=self.blur_threshold_spin.value(),
            enable_similarity_filter=self.similar_filter_check.isChecked(),
            similarity_threshold=self.similar_threshold_spin.value(),
            import_to_project=self.import_check.isChecked(),
            project_dir=self.project_dir,
        )
        self.run_worker(VideoExtractWorker(params), "视频抽帧日志")

    def run_worker(self, worker, title: str) -> None:
        self.start_button.setEnabled(False)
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
        self.start_button.setEnabled(True)
        if self.log_dialog:
            self.log_dialog.append_log(message)
            self.log_dialog.set_progress(100, 100, "完成" if ok else "结束")
            self.log_dialog.mark_finished(ok)
        QMessageBox.information(self, "完成" if ok else "结束", message)
