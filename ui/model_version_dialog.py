# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
from PySide6.QtWidgets import (
    QDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QHeaderView
)

from core.advanced_tools import scan_model_versions, set_current_best_model, save_project_yaml


class ModelVersionDialog(QDialog):
    """模型版本管理。"""

    def __init__(self, parent=None, project_data: dict | None = None, project_manager=None, refresh_callback=None) -> None:
        super().__init__(parent)
        self.project_data = project_data or {}
        self.project_manager = project_manager
        self.refresh_callback = refresh_callback
        self.rows = []
        self.setWindowTitle("模型版本管理")
        self.resize(1000, 620)

        self.table = QTableWidget(0, 5, self)
        self.table.setHorizontalHeaderLabels(["模型名", "来源", "修改时间", "大小MB", "路径"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)

        refresh_btn = QPushButton("刷新", self); refresh_btn.clicked.connect(self.load_models)
        set_btn = QPushButton("设为当前预标注/微调模型", self); set_btn.clicked.connect(self.set_current)
        close_btn = QPushButton("关闭", self); close_btn.clicked.connect(self.close)
        btns = QHBoxLayout(); btns.addStretch(1); btns.addWidget(refresh_btn); btns.addWidget(set_btn); btns.addWidget(close_btn)

        root = QVBoxLayout(self)
        root.addWidget(QLabel("扫描当前项目 models 和 runs 目录下的 .pt 文件，可快速切换 current_best_model。", self))
        root.addWidget(self.table, 1)
        root.addLayout(btns)
        self.load_models()

    def load_models(self) -> None:
        project_root = self.project_data.get("project_root", "")
        if not project_root:
            self.table.setRowCount(0)
            return
        self.rows = scan_model_versions(project_root)
        self.table.setRowCount(len(self.rows))
        for r, item in enumerate(self.rows):
            for c, key in enumerate(["name", "source", "mtime", "size_mb", "path"]):
                self.table.setItem(r, c, QTableWidgetItem(str(item.get(key, ""))))

    def set_current(self) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self.rows):
            QMessageBox.information(self, "提示", "请选择一个模型")
            return
        model_path = self.rows[row]["path"]
        try:
            set_current_best_model(self.project_data, model_path)
            if self.project_manager is not None:
                try:
                    self.project_manager.current_project = self.project_data
                    self.project_manager.save_current_project()
                except Exception:
                    save_project_yaml(self.project_data)
            else:
                save_project_yaml(self.project_data)
            if self.refresh_callback:
                self.refresh_callback()
            QMessageBox.information(self, "成功", f"已设置 current_best_model：\n{model_path}")
        except Exception as e:
            QMessageBox.critical(self, "设置失败", str(e))
