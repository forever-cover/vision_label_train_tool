# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QPushButton, QTextEdit, QVBoxLayout
)

from core.advanced_tools import export_project_zip, import_project_zip, now_stamp


class ProjectPackageDialog(QDialog):
    """项目打包/迁移。"""

    def __init__(self, parent=None, project_dir: str = "") -> None:
        super().__init__(parent)
        self.project_dir = project_dir or ""
        self.setWindowTitle("项目打包与迁移")
        self.resize(900, 620)

        self.project_edit = QLineEdit(self.project_dir, self)
        self.zip_edit = QLineEdit(str(Path(self.project_dir).parent / f"vision_project_{now_stamp()}.zip") if self.project_dir else "", self)
        self.include_runs_check = QCheckBox("打包 runs 训练过程目录", self); self.include_runs_check.setChecked(False)
        self.import_zip_edit = QLineEdit("", self)
        self.import_target_edit = QLineEdit("", self)

        choose_project = QPushButton("选择项目目录", self); choose_project.clicked.connect(lambda: self.choose_dir(self.project_edit))
        choose_zip = QPushButton("选择保存zip", self); choose_zip.clicked.connect(self.choose_save_zip)
        choose_import_zip = QPushButton("选择zip", self); choose_import_zip.clicked.connect(self.choose_open_zip)
        choose_target = QPushButton("选择解压目录", self); choose_target.clicked.connect(lambda: self.choose_dir(self.import_target_edit))
        export_btn = QPushButton("导出项目压缩包", self); export_btn.clicked.connect(self.export_zip)
        import_btn = QPushButton("导入项目压缩包", self); import_btn.clicked.connect(self.import_zip)
        close_btn = QPushButton("关闭", self); close_btn.clicked.connect(self.close)

        r1 = QHBoxLayout(); r1.addWidget(self.project_edit, 1); r1.addWidget(choose_project)
        r2 = QHBoxLayout(); r2.addWidget(self.zip_edit, 1); r2.addWidget(choose_zip)
        f1 = QFormLayout(); f1.addRow("项目目录：", r1); f1.addRow("输出zip：", r2); f1.addRow("可选内容：", self.include_runs_check)
        g1 = QGroupBox("导出项目", self); g1.setLayout(f1)

        r3 = QHBoxLayout(); r3.addWidget(self.import_zip_edit, 1); r3.addWidget(choose_import_zip)
        r4 = QHBoxLayout(); r4.addWidget(self.import_target_edit, 1); r4.addWidget(choose_target)
        f2 = QFormLayout(); f2.addRow("项目zip：", r3); f2.addRow("解压目录：", r4)
        g2 = QGroupBox("导入项目", self); g2.setLayout(f2)

        self.log_text = QTextEdit(self); self.log_text.setReadOnly(True)
        btns = QHBoxLayout(); btns.addStretch(1); btns.addWidget(export_btn); btns.addWidget(import_btn); btns.addWidget(close_btn)
        root = QVBoxLayout(self)
        root.addWidget(QLabel("用于换电脑、备份或交接项目。默认打包 project.yaml、images、labels、labels_meta、models、configs。", self))
        root.addWidget(g1)
        root.addWidget(g2)
        root.addWidget(self.log_text, 1)
        root.addLayout(btns)

    def choose_dir(self, edit: QLineEdit) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择目录", edit.text().strip())
        if d:
            edit.setText(d)

    def choose_save_zip(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "保存项目压缩包", self.zip_edit.text().strip(), "Zip Files (*.zip)")
        if p:
            if not p.lower().endswith(".zip"):
                p += ".zip"
            self.zip_edit.setText(p)

    def choose_open_zip(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "选择项目压缩包", "", "Zip Files (*.zip)")
        if p:
            self.import_zip_edit.setText(p)

    def export_zip(self) -> None:
        try:
            project = self.project_edit.text().strip()
            zip_path = self.zip_edit.text().strip()
            if not project or not zip_path:
                QMessageBox.warning(self, "提示", "请选择项目目录和输出zip")
                return
            out = export_project_zip(project, zip_path, self.include_runs_check.isChecked())
            self.log_text.append(f"导出完成：{out}")
            QMessageBox.information(self, "完成", f"项目压缩包已生成：\n{out}")
        except Exception as e:
            QMessageBox.critical(self, "导出失败", str(e))

    def import_zip(self) -> None:
        try:
            zip_path = self.import_zip_edit.text().strip()
            target = self.import_target_edit.text().strip()
            if not zip_path or not target:
                QMessageBox.warning(self, "提示", "请选择zip和解压目录")
                return
            out = import_project_zip(zip_path, target)
            self.log_text.append(f"导入完成：{out}")
            QMessageBox.information(self, "完成", f"项目已解压到：\n{out}\n\n如需使用，请通过 文件→打开项目 选择其中的 project.yaml。")
        except Exception as e:
            QMessageBox.critical(self, "导入失败", str(e))
