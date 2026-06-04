# -*- coding: utf-8 -*-
from __future__ import annotations

import json
from pathlib import Path
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QPushButton, QDoubleSpinBox, QTextEdit, QVBoxLayout
)

from core.advanced_tools import extract_boxes_from_meta, replace_boxes_in_meta, now_stamp, write_text_report


class PrelabelReviewDialog(QDialog):
    """预标注审核增强：统计/清理低置信度 auto 框。"""

    def __init__(self, parent=None, project_dir: str = "") -> None:
        super().__init__(parent)
        self.project_dir = project_dir or ""
        self.setWindowTitle("预标注审核增强")
        self.resize(900, 650)

        default_meta = str(Path(self.project_dir) / "labels_meta") if self.project_dir else ""
        self.meta_edit = QLineEdit(default_meta, self)
        self.conf_spin = QDoubleSpinBox(self); self.conf_spin.setRange(0.0, 1.0); self.conf_spin.setDecimals(2); self.conf_spin.setSingleStep(0.05); self.conf_spin.setValue(0.35)
        self.only_auto_check = QCheckBox("只统计 source=auto / prelabel 的框", self); self.only_auto_check.setChecked(True)
        self.delete_check = QCheckBox("删除低置信度 auto 框（谨慎）", self); self.delete_check.setChecked(False)
        self.delete_check.setToolTip("只修改 labels_meta JSON；建议先备份项目或先只生成报告。")

        choose_btn = QPushButton("选择 labels_meta 目录", self); choose_btn.clicked.connect(self.choose_meta)
        run_btn = QPushButton("开始扫描/处理", self); run_btn.clicked.connect(self.run_review)
        close_btn = QPushButton("关闭", self); close_btn.clicked.connect(self.close)
        row = QHBoxLayout(); row.addWidget(self.meta_edit, 1); row.addWidget(choose_btn)

        form = QFormLayout()
        form.addRow("元数据目录：", row)
        form.addRow("低置信度阈值：", self.conf_spin)
        form.addRow("统计范围：", self.only_auto_check)
        form.addRow("处理动作：", self.delete_check)
        group = QGroupBox("审核参数", self); group.setLayout(form)

        self.log_text = QTextEdit(self); self.log_text.setReadOnly(True)
        btns = QHBoxLayout(); btns.addStretch(1); btns.addWidget(run_btn); btns.addWidget(close_btn)
        root = QVBoxLayout(self)
        root.addWidget(QLabel("用于快速发现低置信度预标注结果，辅助人工优先审核。", self))
        root.addWidget(group)
        root.addWidget(self.log_text, 1)
        root.addLayout(btns)

    def choose_meta(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择 labels_meta 目录", self.meta_edit.text().strip())
        if d:
            self.meta_edit.setText(d)

    def _is_auto_box(self, box: dict) -> bool:
        source = str(box.get("source", box.get("from", ""))).lower()
        return source in {"auto", "prelabel", "model", "ai"}

    def _get_conf(self, box: dict) -> float:
        for k in ("confidence", "conf", "score", "prob"):
            if k in box:
                try:
                    return float(box.get(k))
                except Exception:
                    pass
        return 1.0

    def run_review(self) -> None:
        meta_dir = Path(self.meta_edit.text().strip())
        if not meta_dir.exists():
            QMessageBox.warning(self, "提示", "labels_meta 目录不存在")
            return
        threshold = float(self.conf_spin.value())
        delete_low = self.delete_check.isChecked()
        if delete_low:
            reply = QMessageBox.question(self, "确认删除", "将删除低置信度 auto 框，建议先备份项目。是否继续？", QMessageBox.Yes | QMessageBox.No)
            if reply != QMessageBox.Yes:
                return
        try:
            files = sorted(meta_dir.glob("*.json"))
            total_boxes = 0
            auto_boxes = 0
            low_boxes = 0
            affected_files = 0
            deleted_boxes = 0
            lines = [f"扫描 JSON：{len(files)}", f"低置信度阈值：{threshold:.2f}", f"删除低置信度：{delete_low}", ""]
            for fp in files:
                try:
                    data = json.loads(fp.read_text(encoding="utf-8"))
                except Exception as e:
                    lines.append(f"[读取失败] {fp}: {e}")
                    continue
                boxes = extract_boxes_from_meta(data)
                new_boxes = []
                file_low = 0
                for box in boxes:
                    total_boxes += 1
                    is_auto = self._is_auto_box(box)
                    if is_auto:
                        auto_boxes += 1
                    conf = self._get_conf(box)
                    should_check = is_auto or not self.only_auto_check.isChecked()
                    if should_check and conf < threshold:
                        low_boxes += 1
                        file_low += 1
                        if delete_low and is_auto:
                            deleted_boxes += 1
                            continue
                    new_boxes.append(box)
                if file_low > 0:
                    affected_files += 1
                    lines.append(f"[低置信度] {fp.name}: {file_low} 个")
                if delete_low and len(new_boxes) != len(boxes):
                    new_data = replace_boxes_in_meta(data, new_boxes)
                    fp.write_text(json.dumps(new_data, ensure_ascii=False, indent=2), encoding="utf-8")
            lines.append("")
            lines.append(f"总框数：{total_boxes}")
            lines.append(f"auto框数：{auto_boxes}")
            lines.append(f"低置信度框数：{low_boxes}")
            lines.append(f"涉及图片/文件数：{affected_files}")
            lines.append(f"实际删除框数：{deleted_boxes}")
            report = write_text_report(meta_dir / f"prelabel_review_{now_stamp()}.txt", "预标注审核增强报告", lines)
            lines.append(f"报告已保存：{report}")
            self.log_text.setPlainText("\n".join(lines))
            QMessageBox.information(self, "完成", f"预标注审核扫描完成。\n报告：{report}")
        except Exception as e:
            QMessageBox.critical(self, "处理失败", str(e))
