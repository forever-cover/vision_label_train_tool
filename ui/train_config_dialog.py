from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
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
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QDoubleSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.env_manager import EnvManager


class CollapsibleGroupBox(QGroupBox):
    def __init__(self, title: str, checked: bool = False, parent=None) -> None:
        super().__init__(title, parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.toggled.connect(self._on_toggled)

    def setContentLayout(self, layout) -> None:
        self.setLayout(layout)
        self._on_toggled(self.isChecked())

    def _on_toggled(self, checked: bool) -> None:
        layout = self.layout()
        if layout is None:
            return
        for i in range(layout.count()):
            item = layout.itemAt(i)
            widget = item.widget()
            if widget is not None:
                widget.setVisible(checked)
            else:
                child_layout = item.layout()
                if child_layout is not None:
                    self._set_layout_visible(child_layout, checked)

    def _set_layout_visible(self, layout, visible: bool) -> None:
        for i in range(layout.count()):
            item = layout.itemAt(i)
            widget = item.widget()
            if widget is not None:
                widget.setVisible(visible)
            else:
                child_layout = item.layout()
                if child_layout is not None:
                    self._set_layout_visible(child_layout, visible)


class TrainConfigDialog(QDialog):
    def __init__(
        self,
        train_config: dict[str, Any] | None = None,
        training_state: dict[str, Any] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("训练参数设置")
        self.resize(780, 640)
        self.setMinimumSize(700, 520)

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

        # ===== 外层滚动区域 =====
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)

        self.scroll_content = QWidget()
        self.scroll_layout = QVBoxLayout(self.scroll_content)
        self.scroll_layout.setContentsMargins(6, 6, 6, 6)
        self.scroll_layout.setSpacing(10)

        # ===== 基本训练参数 =====
        basic_group = QGroupBox("基本训练参数")
        basic_layout = QFormLayout(basic_group)
        basic_layout.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        basic_layout.setFormAlignment(Qt.AlignLeft | Qt.AlignTop)
        basic_layout.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

        self.train_mode_combo = QComboBox()
        self.train_mode_combo.addItem("新训练（new）", "new")
        self.train_mode_combo.addItem("继续微调（finetune）", "finetune")
        self.train_mode_combo.addItem("断点续训（resume）", "resume")

        self.train_backend_value = QLabel("ultralytics")
        self.supported_family_value = QLabel("YOLOv8 / YOLOv5u / YOLO11")
        self.train_backend_value.setWordWrap(False)
        self.supported_family_value.setWordWrap(False)
        self.train_backend_value.setMinimumWidth(220)
        self.supported_family_value.setMinimumWidth(220)

        builtin_model_row = QHBoxLayout()
        self.model_combo = QComboBox()
        self.model_combo.setEditable(False)
        self.model_combo.addItems(self.supported_models)
        builtin_model_row.addWidget(self.model_combo, 1)

        custom_model_row = QHBoxLayout()
        self.custom_model_edit = QLineEdit()
        self.custom_model_edit.setPlaceholderText("可选：选择任意 .pt 模型文件")
        self.model_browse_btn = QPushButton("浏览")
        self.model_browse_btn.clicked.connect(self.browse_custom_model)
        custom_model_row.addWidget(self.custom_model_edit, 1)
        custom_model_row.addWidget(self.model_browse_btn)

        resume_row = QHBoxLayout()
        self.resume_edit = QLineEdit()
        self.resume_edit.setPlaceholderText("resume 模式下可填写 last.pt 或其他 checkpoint / 模型文件")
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
        basic_layout.addRow("内置基础模型：", builtin_model_row)
        basic_layout.addRow("自定义模型路径（可选）：", custom_model_row)
        basic_layout.addRow("续训检查点 / 自定义续训模型：", resume_row)
        basic_layout.addRow("epochs：", self.epochs_spin)
        basic_layout.addRow("imgsz：", self.imgsz_spin)
        basic_layout.addRow("batch：", self.batch_spin)
        basic_layout.addRow("device：", self.device_combo)
        basic_layout.addRow("run_name：", self.run_name_edit)

        # ===== 数据集导出参数 =====
        dataset_group = QGroupBox("数据集导出参数")
        dataset_layout = QFormLayout(dataset_group)
        dataset_layout.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)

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

        # ===== 当前项目训练状态（默认折叠） =====
        state_group = CollapsibleGroupBox("当前项目训练状态", checked=False)
        state_layout = QGridLayout()

        self.current_best_model_value = QLabel("-")
        self.current_best_version_value = QLabel("-")
        self.last_checkpoint_value = QLabel("-")
        self.auto_use_current_best_checkbox = QCheckBox("在 finetune 模式下优先使用 current_best_model")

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
        state_group.setContentLayout(state_layout)

        # ===== 模式说明（默认折叠） =====
        mode_hint_group = CollapsibleGroupBox("模式说明", checked=False)
        mode_hint_layout = QVBoxLayout()
        self.mode_hint_label = QLabel("")
        self.mode_hint_label.setWordWrap(True)
        mode_hint_layout.addWidget(self.mode_hint_label)
        mode_hint_group.setContentLayout(mode_hint_layout)

        # ===== 实际生效配置预览（默认折叠） =====
        effective_group = CollapsibleGroupBox("实际生效配置预览", checked=False)
        effective_layout = QVBoxLayout()
        self.effective_summary_text = QTextEdit()
        self.effective_summary_text.setReadOnly(True)
        self.effective_summary_text.setFixedHeight(95)
        effective_layout.addWidget(self.effective_summary_text)
        effective_group.setContentLayout(effective_layout)

        self.scroll_layout.addWidget(basic_group)
        self.scroll_layout.addWidget(dataset_group)
        self.scroll_layout.addWidget(state_group)
        self.scroll_layout.addWidget(mode_hint_group)
        self.scroll_layout.addWidget(effective_group)
        self.scroll_layout.addStretch()

        self.scroll_area.setWidget(self.scroll_content)
        root_layout.addWidget(self.scroll_area)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self._on_accept)
        self.buttons.rejected.connect(self.reject)
        root_layout.addWidget(self.buttons)

        self.train_mode_combo.currentIndexChanged.connect(self._update_mode_ui)
        self.train_mode_combo.currentIndexChanged.connect(self._update_effective_summary)

        self.model_combo.currentIndexChanged.connect(self._update_effective_summary)
        self.custom_model_edit.textChanged.connect(self._update_effective_summary)
        self.resume_edit.textChanged.connect(self._update_effective_summary)
        self.auto_use_current_best_checkbox.stateChanged.connect(self._update_effective_summary)

        self.epochs_spin.valueChanged.connect(self._update_effective_summary)
        self.imgsz_spin.valueChanged.connect(self._update_effective_summary)
        self.batch_spin.valueChanged.connect(self._update_effective_summary)
        self.device_combo.currentTextChanged.connect(self._update_effective_summary)
        self.run_name_edit.textChanged.connect(self._update_effective_summary)
        self.dataset_dir_name_edit.textChanged.connect(self._update_effective_summary)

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
            self.custom_model_edit.clear()
        elif Path(model_value).exists():
            self.model_combo.setCurrentText(self.supported_models[0] if self.supported_models else "")
            self.custom_model_edit.setText(model_value)
        else:
            if normalized_model_value in self.supported_models:
                self.model_combo.setCurrentText(normalized_model_value)
                self.custom_model_edit.clear()
            else:
                self.model_combo.setCurrentText(self.supported_models[0] if self.supported_models else "")
                self.custom_model_edit.setText(model_value)

        custom_model_path = str(cfg.get("custom_model_path", "") or "").strip()
        if custom_model_path:
            self.custom_model_edit.setText(custom_model_path)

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

        self._update_mode_ui()
        self._update_effective_summary()

    def _get_current_mode(self) -> str:
        return str(self.train_mode_combo.currentData() or "finetune").strip().lower()

    def _current_best_model_path(self) -> str:
        value = str(self.training_state.get("current_best_model", "") or "").strip()
        if value and value != "-" and Path(value).exists():
            return value
        return ""

    def _custom_model_path(self) -> str:
        return self.custom_model_edit.text().strip()

    def _resume_checkpoint_path(self) -> str:
        return self.resume_edit.text().strip()

    def _selected_builtin_model(self) -> str:
        return self.env_manager.normalize_ultralytics_model_name(self.model_combo.currentText().strip())

    def _update_mode_ui(self) -> None:
        mode = self._get_current_mode()

        is_new = mode == "new"
        is_finetune = mode == "finetune"
        is_resume = mode == "resume"

        self.model_combo.setEnabled(is_new)

        self.custom_model_edit.setEnabled(is_finetune or is_resume)
        self.model_browse_btn.setEnabled(is_finetune or is_resume)

        self.auto_use_current_best_checkbox.setEnabled(is_finetune)

        self.resume_edit.setEnabled(is_resume)
        self.resume_browse_btn.setEnabled(is_resume)

        if is_new:
            self.mode_hint_label.setText("new：从内置基础模型开始新训练。")
        elif is_finetune:
            self.mode_hint_label.setText(
                "finetune：从已有模型继续微调。优先级为 current_best_model > 自定义模型路径。"
            )
        else:
            self.mode_hint_label.setText(
                "resume：从 checkpoint 继续训练。优先使用续训检查点；若未填写，则允许使用自定义模型路径。"
            )

    def _update_effective_summary(self) -> None:
        mode = self._get_current_mode()

        builtin_model = self._selected_builtin_model()
        custom_model = self._custom_model_path()
        resume_checkpoint = self._resume_checkpoint_path()
        current_best_model = self._current_best_model_path()
        use_current_best = bool(self.auto_use_current_best_checkbox.isChecked())

        effective_source = "-"
        effective_model = "-"
        effective_resume = "-"

        if mode == "new":
            effective_source = "builtin model"
            effective_model = builtin_model

        elif mode == "finetune":
            if use_current_best and current_best_model:
                effective_source = "current_best_model"
                effective_model = current_best_model
            elif custom_model:
                effective_source = "custom model path"
                effective_model = custom_model
            else:
                effective_source = "(not set)"
                effective_model = "(need current_best_model or custom model path)"

        elif mode == "resume":
            if resume_checkpoint:
                effective_source = "resume_checkpoint"
                effective_resume = resume_checkpoint
            elif custom_model:
                effective_source = "custom model path"
                effective_resume = custom_model
            else:
                effective_source = "(not set)"
                effective_resume = "(need resume_checkpoint or custom model path)"

        lines = [
            f"mode: {mode}",
            f"effective source: {effective_source}",
        ]

        if mode in ("new", "finetune"):
            lines.append(f"effective model: {effective_model}")
        else:
            lines.append(f"effective resume checkpoint: {effective_resume}")

        lines.extend(
            [
                f"device: {self.device_combo.currentText().strip()}",
                f"run_name: {self.run_name_edit.text().strip()}",
                f"dataset_dir_name: {self.dataset_dir_name_edit.text().strip()}",
            ]
        )

        self.effective_summary_text.setPlainText("\n".join(lines))

    def browse_custom_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择自定义模型",
            "",
            "PyTorch Model (*.pt)",
        )
        if path:
            self.custom_model_edit.setText(path)

    def browse_resume_checkpoint(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择续训检查点 / 自定义续训模型",
            "",
            "PyTorch Model (*.pt)",
        )
        if path:
            self.resume_edit.setText(path)

    def _validate_before_accept(self) -> tuple[bool, str]:
        mode = self._get_current_mode()

        run_name = self.run_name_edit.text().strip()
        dataset_dir_name = self.dataset_dir_name_edit.text().strip()
        device = self.device_combo.currentText().strip()

        if not run_name:
            return False, "run_name 不能为空"
        if not dataset_dir_name:
            return False, "dataset_dir_name 不能为空"
        if not device:
            return False, "device 不能为空"

        if mode == "new":
            builtin_model = self._selected_builtin_model()
            if not builtin_model:
                return False, "new 模式下，内置基础模型不能为空"

        elif mode == "finetune":
            current_best_model = self._current_best_model_path()
            use_current_best = bool(self.auto_use_current_best_checkbox.isChecked())
            custom_model = self._custom_model_path()

            if not ((use_current_best and current_best_model) or custom_model):
                return (
                    False,
                    "finetune 模式下，必须提供可用的微调起点：\n"
                    "- 勾选并存在 current_best_model\n"
                    "或\n"
                    "- 填写自定义模型路径"
                )

        elif mode == "resume":
            resume_checkpoint = self._resume_checkpoint_path()
            custom_model = self._custom_model_path()

            if not (resume_checkpoint or custom_model):
                return (
                    False,
                    "resume 模式下，必须提供可用的续训起点：\n"
                    "- 续训检查点 / 自定义续训模型\n"
                    "或\n"
                    "- 自定义模型路径"
                )

        return True, ""

    def _on_accept(self) -> None:
        ok, message = self._validate_before_accept()
        if not ok:
            QMessageBox.warning(self, "提示", message)
            return
        self.accept()

    def _get_selected_model_value(self) -> str:
        mode = self._get_current_mode()

        if mode == "new":
            return self._selected_builtin_model()

        if mode == "finetune":
            custom_model = self._custom_model_path()
            if custom_model:
                return custom_model
            return self._selected_builtin_model()

        custom_model = self._custom_model_path()
        if custom_model:
            return custom_model
        return self._selected_builtin_model()

    def get_train_config(self) -> dict[str, Any]:
        return {
            "train_backend": "ultralytics",
            "supported_family": "YOLOv8 / YOLOv5u / YOLO11",
            "train_mode": self.train_mode_combo.currentData(),
            "model": self._get_selected_model_value(),
            "custom_model_path": self.custom_model_edit.text().strip(),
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