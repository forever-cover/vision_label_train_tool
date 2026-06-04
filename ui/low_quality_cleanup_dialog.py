# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QPushButton, QDoubleSpinBox, QTextEdit, QVBoxLayout
)

from core.advanced_tools import average_hash, blur_score, move_pair_to_quarantine, now_stamp, write_text_report
from core.preprocess_manager import ensure_dir, scan_images


class LowQualityCleanupDialog(QDialog):
    """低质量数据清理：默认移动到隔离目录，不直接删除。"""

    def __init__(self, parent=None, project_dir: str = "") -> None:
        super().__init__(parent)
        self.project_dir = project_dir or ""
        self.setWindowTitle("低质量数据清理")
        self.resize(900, 650)

        default_dir = str(Path(self.project_dir) / "images") if self.project_dir else ""
        self.input_edit = QLineEdit(default_dir, self)
        self.recursive_check = QCheckBox("递归扫描图片", self); self.recursive_check.setChecked(True)
        self.dry_run_check = QCheckBox("只预览，不移动文件", self); self.dry_run_check.setChecked(True)
        self.move_txt_check = QCheckBox("移动图片时同步移动同名 txt", self); self.move_txt_check.setChecked(True)

        self.blur_check = QCheckBox("检查模糊图片", self); self.blur_check.setChecked(True)
        self.blur_spin = QDoubleSpinBox(self); self.blur_spin.setRange(0, 10000); self.blur_spin.setDecimals(1); self.blur_spin.setValue(60.0)
        self.dup_check = QCheckBox("检查近似重复图片", self); self.dup_check.setChecked(False)
        self.damaged_check = QCheckBox("检查无法读取图片", self); self.damaged_check.setChecked(True)

        choose_btn = QPushButton("选择目录", self); choose_btn.clicked.connect(self.choose_input)
        run_btn = QPushButton("开始检查/清理", self); run_btn.clicked.connect(self.run_cleanup)
        close_btn = QPushButton("关闭", self); close_btn.clicked.connect(self.close)
        row = QHBoxLayout(); row.addWidget(self.input_edit, 1); row.addWidget(choose_btn)

        form = QFormLayout()
        form.addRow("图片目录：", row)
        form.addRow("扫描：", self.recursive_check)
        form.addRow("执行方式：", self.dry_run_check)
        form.addRow("标签同步：", self.move_txt_check)
        form.addRow("损坏图片：", self.damaged_check)
        form.addRow("模糊图片：", self.blur_check)
        form.addRow("模糊阈值：", self.blur_spin)
        form.addRow("重复图片：", self.dup_check)
        group = QGroupBox("清理参数", self); group.setLayout(form)

        self.log_text = QTextEdit(self); self.log_text.setReadOnly(True)
        btns = QHBoxLayout(); btns.addStretch(1); btns.addWidget(run_btn); btns.addWidget(close_btn)
        root = QVBoxLayout(self)
        root.addWidget(QLabel("不会直接删除文件；取消“只预览”后，问题图片会被移动到 _quarantine_时间戳 目录。", self))
        root.addWidget(group)
        root.addWidget(self.log_text, 1)
        root.addLayout(btns)

    def choose_input(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择图片目录", self.input_edit.text().strip())
        if d:
            self.input_edit.setText(d)

    def run_cleanup(self) -> None:
        input_dir = self.input_edit.text().strip()
        if not input_dir:
            QMessageBox.warning(self, "提示", "请选择图片目录")
            return
        try:
            root = Path(input_dir)
            images = scan_images(root, recursive=self.recursive_check.isChecked())
            quarantine = ensure_dir(root / f"_quarantine_{now_stamp()}")
            lines = [f"扫描图片：{len(images)}", f"只预览：{self.dry_run_check.isChecked()}", f"隔离目录：{quarantine}", ""]
            seen_hash: dict[str, Path] = {}
            move_count = 0
            for img in images:
                reason = ""
                score = None
                if self.damaged_check.isChecked():
                    score = blur_score(img)
                    if score < 0:
                        reason = "damaged"
                if not reason and self.blur_check.isChecked():
                    score = score if score is not None else blur_score(img)
                    if 0 <= score < float(self.blur_spin.value()):
                        reason = "blur"
                if not reason and self.dup_check.isChecked():
                    h = average_hash(img)
                    if h and h in seen_hash:
                        reason = "duplicate"
                    elif h:
                        seen_hash[h] = img
                if reason:
                    lines.append(f"[{reason}] {img} score={score if score is not None else '-'}")
                    if not self.dry_run_check.isChecked():
                        move_pair_to_quarantine(img, quarantine, reason, self.move_txt_check.isChecked())
                        move_count += 1
            lines.append("")
            lines.append(f"命中问题图片：{sum(1 for x in lines if x.startswith('['))}")
            lines.append(f"实际移动图片：{move_count}")
            report = write_text_report(quarantine / "cleanup_report.txt", "低质量数据清理报告", lines)
            lines.append(f"报告已保存：{report}")
            self.log_text.setPlainText("\n".join(lines))
            QMessageBox.information(self, "完成", f"检查完成。报告：\n{report}")
        except Exception as e:
            QMessageBox.critical(self, "清理失败", str(e))
