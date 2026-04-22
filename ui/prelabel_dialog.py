from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QDoubleSpinBox,
    QVBoxLayout,
)


class PrelabelDialog(QDialog):
    def __init__(
        self,
        model_items: list[dict[str, str]] | None = None,
        default_model_path: str = "",
        default_conf: float = 0.25,
        default_iou: float = 0.45,
        default_skip_existing: bool = True,
        default_backend_type: str = "ultralytics",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("模型预标注")
        self.resize(760, 420)

        self.model_items = model_items or []

        root_layout = QVBoxLayout(self)
        form_layout = QFormLayout()

        self.backend_combo = QComboBox()
        self.backend_combo.addItem("Ultralytics（YOLOv8 / YOLO11 / YOLOv5u）", "ultralytics")
        self.backend_combo.addItem("传统 YOLOv5", "yolov5")
        idx = self.backend_combo.findData(default_backend_type)
        if idx >= 0:
            self.backend_combo.setCurrentIndex(idx)

        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(540)
        self._fill_model_combo(default_model_path)

        model_btn_row = QHBoxLayout()
        self.model_browse_btn = QPushButton("浏览模型")
        self.model_browse_btn.clicked.connect(self.browse_model)
        model_btn_row.addWidget(self.model_combo, 1)
        model_btn_row.addWidget(self.model_browse_btn)

        self.model_path_edit = QLineEdit(default_model_path)
        self.model_path_edit.setReadOnly(True)

        self.range_combo = QComboBox()
        self.range_combo.addItem("全部图片", "all")
        self.range_combo.addItem("仅当前图片", "current")
        self.range_combo.addItem("仅未标注图片", "unlabeled")

        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 1.0)
        self.conf_spin.setSingleStep(0.01)
        self.conf_spin.setDecimals(2)
        self.conf_spin.setValue(float(default_conf))

        self.iou_spin = QDoubleSpinBox()
        self.iou_spin.setRange(0.01, 1.0)
        self.iou_spin.setSingleStep(0.01)
        self.iou_spin.setDecimals(2)
        self.iou_spin.setValue(float(default_iou))

        self.skip_existing_checkbox = QCheckBox("跳过已有标注图片")
        self.skip_existing_checkbox.setChecked(bool(default_skip_existing))

        self.model_combo.currentIndexChanged.connect(self._sync_path_from_combo)

        form_layout.addRow("后端类型：", self.backend_combo)
        form_layout.addRow("可选模型：", model_btn_row)
        form_layout.addRow("当前模型路径：", self.model_path_edit)
        form_layout.addRow("预标注范围：", self.range_combo)
        form_layout.addRow("conf：", self.conf_spin)
        form_layout.addRow("iou：", self.iou_spin)
        form_layout.addRow("", self.skip_existing_checkbox)

        root_layout.addLayout(form_layout)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("开始预标注")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        root_layout.addWidget(self.buttons)

        self._sync_path_from_combo()

    def _fill_model_combo(self, default_model_path: str) -> None:
        self.model_combo.clear()
        matched_index = -1

        for idx, item in enumerate(self.model_items):
            label = item.get("label", item.get("path", ""))
            path = item.get("path", "")
            self.model_combo.addItem(label, path)
            if default_model_path and path == default_model_path:
                matched_index = idx

        self.model_combo.addItem("手动浏览的外部模型", "__browse__")

        if matched_index >= 0:
            self.model_combo.setCurrentIndex(matched_index)
        elif self.model_combo.count() > 0:
            self.model_combo.setCurrentIndex(0)

    def _sync_path_from_combo(self) -> None:
        path = self.model_combo.currentData()
        if path and path != "__browse__":
            self.model_path_edit.setText(str(path))

    def browse_model(self) -> None:
        model_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型文件",
            "",
            "PyTorch Model (*.pt)",
        )
        if model_path:
            self.model_path_edit.setText(model_path)
            idx = self.model_combo.findData(model_path)
            if idx >= 0:
                self.model_combo.setCurrentIndex(idx)
            else:
                browse_idx = self.model_combo.findData("__browse__")
                if browse_idx >= 0:
                    self.model_combo.setCurrentIndex(browse_idx)

    def get_options(self) -> dict[str, Any]:
        return {
            "backend_type": self.backend_combo.currentData(),
            "model_path": self.model_path_edit.text().strip(),
            "range_mode": self.range_combo.currentData(),
            "conf": float(self.conf_spin.value()),
            "iou": float(self.iou_spin.value()),
            "skip_existing": bool(self.skip_existing_checkbox.isChecked()),
        }