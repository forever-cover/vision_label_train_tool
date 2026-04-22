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
    QSpinBox,
    QVBoxLayout,
)


class ExportDialog(QDialog):
    def __init__(
        self,
        model_items: list[dict[str, str]] | None = None,
        default_model_path: str = "",
        default_output_dir: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("模型导出")
        self.resize(760, 360)

        self.model_items = model_items or []

        root_layout = QVBoxLayout(self)
        form_layout = QFormLayout()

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

        self.format_combo = QComboBox()
        self.format_combo.addItem("ONNX", "onnx")
        self.format_combo.addItem("OpenVINO", "openvino")
        self.format_combo.addItem("TensorRT Engine", "engine")
        self.format_combo.addItem("TorchScript", "torchscript")
        self.format_combo.addItem("NCNN", "ncnn")

        output_row = QHBoxLayout()
        self.output_dir_edit = QLineEdit(default_output_dir)
        self.output_dir_browse_btn = QPushButton("浏览目录")
        self.output_dir_browse_btn.clicked.connect(self.browse_output_dir)
        output_row.addWidget(self.output_dir_edit, 1)
        output_row.addWidget(self.output_dir_browse_btn)

        self.imgsz_spin = QSpinBox()
        self.imgsz_spin.setRange(32, 4096)
        self.imgsz_spin.setSingleStep(32)
        self.imgsz_spin.setValue(640)

        self.device_combo = QComboBox()
        self.device_combo.setEditable(True)
        self.device_combo.addItems(["cpu", "0", "auto"])

        self.half_checkbox = QCheckBox("half(FP16)")
        self.int8_checkbox = QCheckBox("int8")

        self.model_combo.currentIndexChanged.connect(self._sync_path_from_combo)

        form_layout.addRow("可选模型：", model_btn_row)
        form_layout.addRow("当前模型路径：", self.model_path_edit)
        form_layout.addRow("导出格式：", self.format_combo)
        form_layout.addRow("导出目录：", output_row)
        form_layout.addRow("imgsz：", self.imgsz_spin)
        form_layout.addRow("device：", self.device_combo)
        form_layout.addRow("", self.half_checkbox)
        form_layout.addRow("", self.int8_checkbox)

        root_layout.addLayout(form_layout)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("开始导出")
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

    def browse_output_dir(self) -> None:
        output_dir = QFileDialog.getExistingDirectory(self, "选择导出目录")
        if output_dir:
            self.output_dir_edit.setText(output_dir)

    def get_options(self) -> dict[str, Any]:
        return {
            "model_path": self.model_path_edit.text().strip(),
            "export_format": self.format_combo.currentData(),
            "output_dir": self.output_dir_edit.text().strip(),
            "imgsz": int(self.imgsz_spin.value()),
            "device": self.device_combo.currentText().strip(),
            "half": bool(self.half_checkbox.isChecked()),
            "int8": bool(self.int8_checkbox.isChecked()),
        }
