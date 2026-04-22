from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QDoubleSpinBox,
    QVBoxLayout,
)

from core.env_manager import EnvManager


class TrainConfigDialog(QDialog):
    def __init__(
        self,
        train_config: dict[str, Any] | None = None,
        training_state: dict[str, Any] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("训练参数设置")
        self.resize(820, 620)

        self.train_config = train_config or {}
        self.training_state = training_state or {}
        self.env_manager = EnvManager()
        self.supported_models = self.env_manager.get_supported_train_models()

        self._init_ui()
        self._load_data()

    def _init_ui(self) -> None:
        root_layout = QVBoxLayout(self)

        self.support_hint_label = QLabel(
            "当前一键训练主线仅支持 Ultralytics 体系：YOLOv8 / YOLOv5u / YOLO11。"
        )
        self.support_hint_label.setWordWrap(True)
        root_layout.addWidget(self.support_hint_label)

        # ===== 基本训练参数 =====
        basic_group = QGroupBox("基本训练参数")
        basic_layout = QFormLayout(basic_group)

        self.train_mode_combo = QComboBox()
        self.train_mode_combo.addItem("新训练（new）", "new")
        self.train_mode_combo.addItem("继续微调（finetune）", "finetune")
        self.train_mode_combo.addItem("断点续训（resume）", "resume")

        self.train_backend_value = QLabel("ultralytics")
        self.supported_family_value = QLabel("YOLOv8 / YOLOv5u / YOLO11")
        self.train_backend_value.setWordWrap(True)
        self.supported_family_value.setWordWrap(True)

        # ===== 基础模型：内置模型 + 外部模型 =====
        model_outer_layout = QVBoxLayout()

        builtin_model_row = QHBoxLayout()
        self.model_combo = QComboBox()
        self.model_combo.setEditable(False)
        self.model_combo.addItems(self.supported_models)
        builtin_model_row.addWidget(self.model_combo, 1)

        external_model_row = QHBoxLayout()
        self.external_model_edit = QLineEdit()
        self.external_model_edit.setPlaceholderText("可选：浏览外部 .pt 模型；留空则使用上方内置模型")
        self.model_browse_btn = QPushButton("浏览外部模型")
        self.model_browse_btn.clicked.connect(self.browse_base_model)
        external_model_row.addWidget(self.external_model_edit, 1)
        external_model_row.addWidget(self.model_browse_btn)

        model_outer_layout.addLayout(builtin_model_row)
        model_outer_layout.addLayout(external_model_row)

        resume_row = QHBoxLayout()
        self.resume_edit = QLineEdit()
        self.resume_browse_btn = QPushButton("浏览")
        self.resume_browse_btn.clicked.connect(self.browse_resume_checkpoint)
        resume_row.addWidget(self.resume_edit, 1)
        resume_row.addWidget(self.resume_browse_btn)

        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 100000)

        self.imgsz_spin = QSpinBox()
        self.imgsz_spin.setRange(32, 4096)
        self.imgsz_spin.setSingleStep(32)

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 4096)

        self.device_combo = QComboBox()
        self.device_combo.setEditable(True)
        self.device_combo.addItems(["auto", "cpu", "0", "1"])

        self.run_name_edit = QLineEdit()

        basic_layout.addRow("训练后端：", self.train_backend_value)
        basic_layout.addRow("支持模型族：", self.supported_family_value)
        basic_layout.addRow("训练模式：", self.train_mode_combo)
        basic_layout.addRow("基础模型 / 微调起点：", model_outer_layout)
        basic_layout.addRow("断点续训 checkpoint：", resume_row)
        basic_layout.addRow("epochs：", self.epochs_spin)
        basic_layout.addRow("imgsz：", self.imgsz_spin)
        basic_layout.addRow("batch：", self.batch_spin)
        basic_layout.addRow("device：", self.device_combo)
        basic_layout.addRow("run_name：", self.run_name_edit)

        # ===== 数据集导出参数 =====
        dataset_group = QGroupBox("数据集导出参数")
        dataset_layout = QFormLayout(dataset_group)

        self.val_ratio_spin = QDoubleSpinBox()
        self.val_ratio_spin.setRange(0.01, 0.95)
        self.val_ratio_spin.setDecimals(2)
        self.val_ratio_spin.setSingleStep(0.01)

        self.split_seed_spin = QSpinBox()
        self.split_seed_spin.setRange(0, 999999999)

        self.dataset_dir_name_edit = QLineEdit()

        dataset_layout.addRow("val_ratio：", self.val_ratio_spin)
        dataset_layout.addRow("split_seed：", self.split_seed_spin)
        dataset_layout.addRow("dataset_dir_name：", self.dataset_dir_name_edit)

        # ===== 当前项目训练状态显示 =====
        state_group = QGroupBox("当前项目训练状态")
        state_layout = QGridLayout(state_group)

        self.current_best_model_value = QLabel("-")
        self.current_best_version_value = QLabel("-")
        self.last_checkpoint_value = QLabel("-")
        self.auto_use_current_best_checkbox = QCheckBox("继续微调时优先使用 current_best_model")

        self.current_best_model_value.setWordWrap(True)
        self.current_best_version_value.setWordWrap(True)
        self.last_checkpoint_value.setWordWrap(True)

        state_layout.addWidget(QLabel("current_best_version："), 0, 0)
        state_layout.addWidget(self.current_best_version_value, 0, 1)

        state_layout.addWidget(QLabel("current_best_model："), 1, 0)
        state_layout.addWidget(self.current_best_model_value, 1, 1)

        state_layout.addWidget(QLabel("last_checkpoint："), 2, 0)
        state_layout.addWidget(self.last_checkpoint_value, 2, 1)

        state_layout.addWidget(self.auto_use_current_best_checkbox, 3, 0, 1, 2)

        root_layout.addWidget(basic_group)
        root_layout.addWidget(dataset_group)
        root_layout.addWidget(state_group)

        self.mode_hint_label = QLabel("")
        self.mode_hint_label.setWordWrap(True)
        root_layout.addWidget(self.mode_hint_label)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        root_layout.addWidget(self.buttons)

        self.train_mode_combo.currentIndexChanged.connect(self._update_mode_state)

    def _load_data(self) -> None:
        cfg = self.train_config
        state = self.training_state

        mode = str(cfg.get("train_mode", "finetune") or "finetune").strip().lower()
        mode_index = self.train_mode_combo.findData(mode)
        if mode_index < 0:
            mode_index = self.train_mode_combo.findData("finetune")
        self.train_mode_combo.setCurrentIndex(mode_index)

        train_backend = str(cfg.get("train_backend", "ultralytics") or "ultralytics")
        supported_family = str(cfg.get("supported_family", "YOLOv8 / YOLOv5u / YOLO11") or "YOLOv8 / YOLOv5u / YOLO11")
        self.train_backend_value.setText(train_backend)
        self.supported_family_value.setText(supported_family)

        model_value = str(cfg.get("model", "yolov8n.pt") or "yolov8n.pt").strip()
        normalized_model_value = self.env_manager.normalize_ultralytics_model_name(model_value)

        if normalized_model_value in self.supported_models:
            self.model_combo.setCurrentText(normalized_model_value)
            self.external_model_edit.clear()
        elif Path(model_value).exists():
            self.model_combo.setCurrentText(self.supported_models[0] if self.supported_models else "")
            self.external_model_edit.setText(model_value)
        else:
            # 兜底：未知名字时先尝试显示归一化后的结果
            if normalized_model_value in self.supported_models:
                self.model_combo.setCurrentText(normalized_model_value)
                self.external_model_edit.clear()
            else:
                self.model_combo.setCurrentText(self.supported_models[0] if self.supported_models else "")
                self.external_model_edit.setText(model_value)

        self.resume_edit.setText(str(cfg.get("resume_checkpoint", "") or ""))

        self.epochs_spin.setValue(int(cfg.get("epochs", 100)))
        self.imgsz_spin.setValue(int(cfg.get("imgsz", 640)))
        self.batch_spin.setValue(int(cfg.get("batch", 16)))
        self.device_combo.setCurrentText(str(cfg.get("device", "auto") or "auto"))
        self.run_name_edit.setText(str(cfg.get("run_name", "exp") or "exp"))

        self.val_ratio_spin.setValue(float(cfg.get("val_ratio", 0.2)))
        self.split_seed_spin.setValue(int(cfg.get("split_seed", 42)))
        self.dataset_dir_name_edit.setText(str(cfg.get("dataset_dir_name", "yolo_dataset") or "yolo_dataset"))

        self.current_best_version_value.setText(str(state.get("current_best_version", "") or "-"))
        self.current_best_model_value.setText(str(state.get("current_best_model", "") or "-"))
        self.last_checkpoint_value.setText(str(state.get("last_checkpoint", "") or "-"))
        self.auto_use_current_best_checkbox.setChecked(bool(state.get("auto_use_current_best", True)))

        self._update_mode_state()

    def _update_mode_state(self) -> None:
        mode = self.train_mode_combo.currentData()
        is_resume = mode == "resume"

        self.resume_edit.setEnabled(is_resume)
        self.resume_browse_btn.setEnabled(is_resume)

        self.model_combo.setEnabled(not is_resume)
        self.external_model_edit.setEnabled(not is_resume)
        self.model_browse_btn.setEnabled(not is_resume)

        if mode == "new":
            self.mode_hint_label.setText(
                "说明：新训练模式会从“内置模型”或“外部模型”开始训练，不使用 current_best_model。"
            )
        elif mode == "finetune":
            self.mode_hint_label.setText(
                "说明：继续微调模式下，若勾选“优先使用 current_best_model”，且项目中已有 current_best_model，"
                "则训练会优先从 current_best_model 开始；否则使用“基础模型 / 微调起点”。"
            )
        else:
            self.mode_hint_label.setText(
                "说明：断点续训模式会直接使用“断点续训 checkpoint”字段对应的 last.pt / checkpoint 恢复训练。"
            )

    def browse_base_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择外部基础模型 / 微调起点",
            "",
            "PyTorch Model (*.pt)",
        )
        if path:
            self.external_model_edit.setText(path)

    def browse_resume_checkpoint(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择断点续训 checkpoint",
            "",
            "PyTorch Model (*.pt)",
        )
        if path:
            self.resume_edit.setText(path)

    def _get_selected_model_value(self) -> str:
        external_path = self.external_model_edit.text().strip()
        if external_path:
            return external_path

        model_name = self.model_combo.currentText().strip()
        return self.env_manager.normalize_ultralytics_model_name(model_name)

    def get_train_config(self) -> dict[str, Any]:
        return {
            "train_backend": "ultralytics",
            "supported_family": "YOLOv8 / YOLOv5u / YOLO11",
            "train_mode": self.train_mode_combo.currentData(),
            "model": self._get_selected_model_value(),
            "resume_checkpoint": self.resume_edit.text().strip(),
            "epochs": int(self.epochs_spin.value()),
            "imgsz": int(self.imgsz_spin.value()),
            "batch": int(self.batch_spin.value()),
            "device": self.device_combo.currentText().strip(),
            "run_name": self.run_name_edit.text().strip(),
            "val_ratio": float(self.val_ratio_spin.value()),
            "split_seed": int(self.split_seed_spin.value()),
            "dataset_dir_name": self.dataset_dir_name_edit.text().strip(),
        }

    def get_training_state_updates(self) -> dict[str, Any]:
        return {
            "auto_use_current_best": bool(self.auto_use_current_best_checkbox.isChecked()),
        }