# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QTabWidget,
)

from core.advanced_tools import scan_dataset_stats, save_dataset_stats_report


class DatasetStatsWorker(QObject):
    """后台执行数据集统计，避免主界面卡死。"""

    finished = Signal(dict)
    error = Signal(str)

    def __init__(
        self,
        input_dir: str,
        report_dir: str,
        recursive: bool,
        class_names: list[str],
    ) -> None:
        super().__init__()
        self.input_dir = input_dir
        self.report_dir = report_dir
        self.recursive = recursive
        self.class_names = class_names

    def run(self) -> None:
        try:
            stats = scan_dataset_stats(
                self.input_dir,
                recursive=self.recursive,
                class_count=len(self.class_names),
            )
            txt_path, csv_path = save_dataset_stats_report(
                stats,
                self.report_dir,
                self.class_names,
            )
            self.finished.emit(
                {
                    "stats": stats,
                    "txt_path": str(txt_path),
                    "csv_path": str(csv_path),
                }
            )
        except Exception as e:
            self.error.emit(str(e))


class DatasetStatsDialog(QDialog):
    """数据集统计可视化。"""

    MAX_ISSUE_DISPLAY_LINES = 5000

    def __init__(self, parent=None, project_dir: str = "", class_names: list[str] | None = None) -> None:
        super().__init__(parent)
        self.project_dir = project_dir or ""
        self.class_names = class_names or []
        self.stats_thread: QThread | None = None
        self.stats_worker: DatasetStatsWorker | None = None

        self.setWindowTitle("数据集统计可视化")
        self.resize(980, 700)

        default_dir = str(Path(self.project_dir) / "images") if self.project_dir else ""
        self.input_edit = QLineEdit(default_dir, self)
        self.report_edit = QLineEdit(str(Path(self.project_dir) / "reports") if self.project_dir else "", self)
        self.recursive_check = QCheckBox("递归扫描图片", self)
        self.recursive_check.setChecked(True)

        in_btn = QPushButton("选择目录", self)
        in_btn.clicked.connect(lambda: self.choose_dir(self.input_edit))
        report_btn = QPushButton("选择报告目录", self)
        report_btn.clicked.connect(lambda: self.choose_dir(self.report_edit))
        self.run_btn = QPushButton("开始统计", self)
        self.run_btn.clicked.connect(self.run_stats)
        self.close_btn = QPushButton("关闭", self)
        self.close_btn.clicked.connect(self.close)

        form = QFormLayout()
        row1 = QHBoxLayout()
        row1.addWidget(self.input_edit, 1)
        row1.addWidget(in_btn)
        row2 = QHBoxLayout()
        row2.addWidget(self.report_edit, 1)
        row2.addWidget(report_btn)
        form.addRow("图片目录：", row1)
        form.addRow("报告目录：", row2)
        form.addRow("扫描：", self.recursive_check)
        group = QGroupBox("统计输入", self)
        group.setLayout(form)

        self.status_label = QLabel("状态：未开始", self)
        self.status_label.setStyleSheet("color: #555555;")

        self.summary_text = QTextEdit(self)
        self.summary_text.setReadOnly(True)
        self.class_table = QTableWidget(0, 3, self)
        self.class_table.setHorizontalHeaderLabels(["类别ID", "类别名", "框数量"])
        self.size_table = QTableWidget(0, 2, self)
        self.size_table.setHorizontalHeaderLabels(["图片尺寸", "图片数量"])
        self.box_table = QTableWidget(0, 2, self)
        self.box_table.setHorizontalHeaderLabels(["每图框数量", "图片数量"])
        self.issue_text = QTextEdit(self)
        self.issue_text.setReadOnly(True)
        for tb in (self.class_table, self.size_table, self.box_table):
            tb.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

        tabs = QTabWidget(self)
        tabs.addTab(self.summary_text, "总览")
        tabs.addTab(self.class_table, "类别分布")
        tabs.addTab(self.size_table, "尺寸分布")
        tabs.addTab(self.box_table, "框数量分布")
        tabs.addTab(self.issue_text, "问题明细")

        btns = QHBoxLayout()
        btns.addStretch(1)
        btns.addWidget(self.run_btn)
        btns.addWidget(self.close_btn)
        root = QVBoxLayout(self)
        root.addWidget(QLabel("用于训练前查看类别数量、图片尺寸、空标签、缺失标签和异常标签。", self))
        root.addWidget(group)
        root.addWidget(self.status_label)
        root.addWidget(tabs, 1)
        root.addLayout(btns)

    def choose_dir(self, edit: QLineEdit) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择目录", edit.text().strip())
        if d:
            edit.setText(d)

    def _fill_table(self, table: QTableWidget, rows: list[list[object]]) -> None:
        table.setSortingEnabled(False)
        table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                table.setItem(r, c, QTableWidgetItem(str(value)))
        table.setSortingEnabled(True)

    def _set_running_state(self, running: bool) -> None:
        self.run_btn.setEnabled(not running)
        self.close_btn.setEnabled(not running)
        self.input_edit.setEnabled(not running)
        self.report_edit.setEnabled(not running)
        self.recursive_check.setEnabled(not running)
        if running:
            self.status_label.setText("状态：正在后台统计，请等待；窗口不会再因为扫描图片而卡死。")
        else:
            self.status_label.setText("状态：统计结束")

    def run_stats(self) -> None:
        input_dir = self.input_edit.text().strip()
        if not input_dir:
            QMessageBox.warning(self, "提示", "请选择图片目录")
            return
        if not Path(input_dir).exists():
            QMessageBox.warning(self, "提示", f"图片目录不存在：{input_dir}")
            return
        if self.stats_thread is not None and self.stats_thread.isRunning():
            QMessageBox.information(self, "提示", "当前统计任务正在运行")
            return

        report_dir = self.report_edit.text().strip() or str(Path(input_dir) / "reports")

        self.summary_text.setPlainText("正在后台统计数据集，请等待...\n\n说明：大目录会耗时较长，但窗口应保持可响应。")
        self.issue_text.clear()
        self.class_table.setRowCount(0)
        self.size_table.setRowCount(0)
        self.box_table.setRowCount(0)

        self._set_running_state(True)
        self.stats_thread = QThread(self)
        self.stats_worker = DatasetStatsWorker(
            input_dir=input_dir,
            report_dir=report_dir,
            recursive=self.recursive_check.isChecked(),
            class_names=self.class_names[:],
        )
        self.stats_worker.moveToThread(self.stats_thread)

        self.stats_thread.started.connect(self.stats_worker.run)
        self.stats_worker.finished.connect(self.on_stats_finished)
        self.stats_worker.error.connect(self.on_stats_error)
        self.stats_worker.finished.connect(self.stats_thread.quit)
        self.stats_worker.finished.connect(self.stats_worker.deleteLater)
        self.stats_thread.finished.connect(self.stats_thread.deleteLater)
        self.stats_thread.finished.connect(self._clear_worker_refs)
        self.stats_thread.start()

    def _clear_worker_refs(self) -> None:
        self.stats_thread = None
        self.stats_worker = None

    def on_stats_error(self, message: str) -> None:
        self._set_running_state(False)
        QMessageBox.critical(self, "统计失败", message)

    def on_stats_finished(self, result: dict[str, Any]) -> None:
        stats = result["stats"]
        txt_path = result.get("txt_path", "")
        csv_path = result.get("csv_path", "")

        self.summary_text.setPlainText(
            "数据集统计完成\n\n"
            f"图片数量：{stats.image_count}\n"
            f"txt数量：{stats.txt_count}\n"
            f"标注框总数：{stats.total_box_count}\n"
            f"缺少标签图片：{stats.missing_txt_count}\n"
            f"空标签文件：{stats.empty_txt_count}\n"
            f"多余txt标签：{stats.orphan_txt_count}\n"
            f"损坏/不可读取图片：{stats.damaged_image_count}\n"
            f"问题数量：{len(stats.issues)}\n\n"
            f"报告TXT：{txt_path}\n"
            f"报告CSV：{csv_path}"
        )

        class_rows = []
        for cid in sorted(stats.class_counter):
            name = self.class_names[cid] if 0 <= cid < len(self.class_names) else f"class_{cid}"
            class_rows.append([cid, name, stats.class_counter[cid]])
        self._fill_table(self.class_table, class_rows)
        self._fill_table(
            self.size_table,
            [[k, v] for k, v in sorted(stats.size_counter.items(), key=lambda kv: (-kv[1], kv[0]))],
        )
        self._fill_table(
            self.box_table,
            [[k, v] for k, v in sorted(stats.box_per_image_counter.items())],
        )

        if stats.issues:
            shown = stats.issues[: self.MAX_ISSUE_DISPLAY_LINES]
            text = "\n".join(shown)
            if len(stats.issues) > self.MAX_ISSUE_DISPLAY_LINES:
                text += (
                    f"\n\n[提示] 问题明细共 {len(stats.issues)} 条，界面仅显示前 "
                    f"{self.MAX_ISSUE_DISPLAY_LINES} 条；完整内容请查看报告TXT。"
                )
            self.issue_text.setPlainText(text)
        else:
            self.issue_text.setPlainText("未发现明显问题。")

        self._set_running_state(False)

    def closeEvent(self, event) -> None:
        if self.stats_thread is not None and self.stats_thread.isRunning():
            QMessageBox.warning(self, "提示", "当前统计任务仍在进行中，请等待完成后再关闭。")
            event.ignore()
            return
        super().closeEvent(event)
