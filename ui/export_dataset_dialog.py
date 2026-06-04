from __future__ import annotations

from pathlib import Path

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
    QPushButton,
    QSpinBox,
    QDoubleSpinBox,
    QVBoxLayout,
    QScrollArea,
    QWidget,
)


class ExportDatasetDialog(QDialog):
    """
    数据集导出对话框

    支持三种导出目标：
    1. ultralytics_only
    2. legacy_yolov5_only
    3. both

    返回字段兼容原有导出逻辑，并额外提供：
    - export_target
    - yolov5_root
    - legacy_export_dir   # 注意：这里返回的是“最终输出目录”，不是基础目录
    - legacy_weights
    - generate_yolov5_bat

    本版优化：
    - 主体内容加入 QScrollArea，避免窗口内容过长时溢出屏幕；
    - 底部 OK / Cancel 按钮固定在窗口底部，不随内容滚动。
    """

    EXPORT_TARGET_ULTRA = "ultralytics_only"
    EXPORT_TARGET_LEGACY = "legacy_yolov5_only"
    EXPORT_TARGET_BOTH = "both"

    def __init__(
        self,
        default_dataset_dir_name: str = "yolo_dataset",
        default_val_ratio: float = 0.2,
        default_split_seed: int = 42,
        default_train_model: str = "yolov8n.pt",
        default_epochs: int = 100,
        default_imgsz: int = 640,
        default_batch: int = 16,
        default_device: str = "auto",
        default_workers: int = 8,
        default_project: str = "runs/train",
        default_name: str = "exp",
        default_train_mode: str = "new",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("导出 YOLO 数据集 / 训练包")
        self.resize(920, 720)
        self.setMinimumSize(760, 520)

        self.default_train_model = default_train_model
        self.default_train_mode = str(default_train_mode or "new").strip().lower()

        self._init_ui(
            default_dataset_dir_name=default_dataset_dir_name,
            default_val_ratio=default_val_ratio,
            default_split_seed=default_split_seed,
            default_train_model=default_train_model,
            default_epochs=default_epochs,
            default_imgsz=default_imgsz,
            default_batch=default_batch,
            default_device=default_device,
            default_workers=default_workers,
            default_project=default_project,
            default_name=default_name,
        )
        self._update_target_ui()
        self._update_legacy_export_preview()

    def _init_ui(
        self,
        default_dataset_dir_name: str,
        default_val_ratio: float,
        default_split_seed: int,
        default_train_model: str,
        default_epochs: int,
        default_imgsz: int,
        default_batch: int,
        default_device: str,
        default_workers: int,
        default_project: str,
        default_name: str,
    ) -> None:
        root_layout = QVBoxLayout(self)

        mode_text_map = {
            "new": "新训练（new）",
            "finetune": "继续微调（finetune）",
            "resume": "断点续训（resume）",
        }
        mode_text = mode_text_map.get(self.default_train_mode, self.default_train_mode)

        self.header_label = QLabel(
            "说明：\n"
            "1. 软件内一键训练仅支持 Ultralytics（YOLOv8 / YOLOv5u / YOLO11）。\n"
            "2. 老版 YOLOv5 仅支持导出训练包，不支持软件内直接一键训练。\n"
            "3. Legacy YOLOv5 导出时，建议把训练包输出到 yolov5 仓库目录内，或其同级目录。\n"
            "4. Legacy YOLOv5 的“实际输出目录”会自动按“训练包基础目录 / dataset_dir_name”拼接。\n"
            "5. 当前导出生成的 Ultralytics 训练脚本将跟随项目训练模式 train_mode 自动生成：new / finetune / resume。"
        )
        self.header_label.setWordWrap(True)
        root_layout.addWidget(self.header_label)

        self.train_mode_hint_label = QLabel(
            f"当前导出将跟随项目 train_mode：{mode_text}"
        )
        self.train_mode_hint_label.setWordWrap(True)
        self.train_mode_hint_label.setStyleSheet(
            """
            QLabel {
                color: #1f4e79;
                font-size: 13px;
                font-weight: 600;
                padding: 4px 0px 8px 0px;
            }
            """
        )
        root_layout.addWidget(self.train_mode_hint_label)

        # ===== 导出目标 =====
        target_group = QGroupBox("导出目标")
        target_layout = QFormLayout(target_group)

        self.export_target_combo = QComboBox()
        self.export_target_combo.addItem("仅导出 Ultralytics 包", self.EXPORT_TARGET_ULTRA)
        self.export_target_combo.addItem("仅导出 Legacy YOLOv5 包", self.EXPORT_TARGET_LEGACY)
        self.export_target_combo.addItem("同时导出两种包", self.EXPORT_TARGET_BOTH)
        self.export_target_combo.currentIndexChanged.connect(self._update_target_ui)

        target_layout.addRow("导出目标：", self.export_target_combo)

        # ===== 通用数据集参数 =====
        dataset_group = QGroupBox("通用数据集参数")
        dataset_layout = QFormLayout(dataset_group)

        self.dataset_dir_name_edit = QLineEdit(default_dataset_dir_name)
        self.dataset_dir_name_edit.textChanged.connect(self._update_legacy_export_preview)

        self.val_ratio_spin = QDoubleSpinBox()
        self.val_ratio_spin.setRange(0.01, 0.95)
        self.val_ratio_spin.setDecimals(2)
        self.val_ratio_spin.setSingleStep(0.01)
        self.val_ratio_spin.setValue(default_val_ratio)

        self.split_seed_spin = QSpinBox()
        self.split_seed_spin.setRange(0, 999999999)
        self.split_seed_spin.setValue(default_split_seed)

        dataset_layout.addRow("dataset_dir_name：", self.dataset_dir_name_edit)
        dataset_layout.addRow("val_ratio：", self.val_ratio_spin)
        dataset_layout.addRow("split_seed：", self.split_seed_spin)

        # ===== Ultralytics 包配置 =====
        self.ultra_group = QGroupBox("Ultralytics 训练包配置")
        ultra_layout = QFormLayout(self.ultra_group)

        self.generate_ultralytics_script_checkbox = QCheckBox("生成 train_ultralytics.py")
        self.generate_ultralytics_script_checkbox.setChecked(True)

        self.ultra_model_edit = QLineEdit(default_train_model)

        self.ultra_epochs_spin = QSpinBox()
        self.ultra_epochs_spin.setRange(1, 100000)
        self.ultra_epochs_spin.setValue(default_epochs)

        self.ultra_imgsz_spin = QSpinBox()
        self.ultra_imgsz_spin.setRange(32, 4096)
        self.ultra_imgsz_spin.setSingleStep(32)
        self.ultra_imgsz_spin.setValue(default_imgsz)

        self.ultra_batch_spin = QSpinBox()
        self.ultra_batch_spin.setRange(1, 4096)
        self.ultra_batch_spin.setValue(default_batch)

        self.ultra_device_combo = QComboBox()
        self.ultra_device_combo.setEditable(True)
        self.ultra_device_combo.addItems(["auto", "cpu", "0", "1"])
        self.ultra_device_combo.setCurrentText(default_device)

        self.ultra_workers_spin = QSpinBox()
        self.ultra_workers_spin.setRange(0, 128)
        self.ultra_workers_spin.setValue(default_workers)

        self.ultra_project_edit = QLineEdit(default_project)
        self.ultra_name_edit = QLineEdit(default_name)

        self.ultra_mode_follow_hint = QLabel(
            f"当前 Ultralytics 脚本将跟随 train_mode：{mode_text}"
        )
        self.ultra_mode_follow_hint.setWordWrap(True)
        self.ultra_mode_follow_hint.setStyleSheet("color: #555555;")

        ultra_layout.addRow("生成训练脚本：", self.generate_ultralytics_script_checkbox)
        ultra_layout.addRow("基础模型：", self.ultra_model_edit)
        ultra_layout.addRow("epochs：", self.ultra_epochs_spin)
        ultra_layout.addRow("imgsz：", self.ultra_imgsz_spin)
        ultra_layout.addRow("batch：", self.ultra_batch_spin)
        ultra_layout.addRow("device：", self.ultra_device_combo)
        ultra_layout.addRow("workers：", self.ultra_workers_spin)
        ultra_layout.addRow("project：", self.ultra_project_edit)
        ultra_layout.addRow("name：", self.ultra_name_edit)
        ultra_layout.addRow("模式提示：", self.ultra_mode_follow_hint)

        # ===== Legacy YOLOv5 包配置 =====
        self.legacy_group = QGroupBox("Legacy YOLOv5 训练包配置")
        legacy_layout = QFormLayout(self.legacy_group)

        self.generate_legacy_script_checkbox = QCheckBox("生成 train_yolov5.py")
        self.generate_legacy_script_checkbox.setChecked(True)

        self.generate_yolov5_bat_checkbox = QCheckBox("同时生成 run_train_yolov5.bat")
        self.generate_yolov5_bat_checkbox.setChecked(True)

        yolov5_root_row = QHBoxLayout()
        self.yolov5_root_edit = QLineEdit()
        self.yolov5_root_edit.setPlaceholderText("选择老版 yolov5 仓库根目录（目录下应有 train.py）")
        self.yolov5_root_browse_btn = QPushButton("浏览")
        self.yolov5_root_browse_btn.clicked.connect(self._browse_yolov5_root)
        yolov5_root_row.addWidget(self.yolov5_root_edit, 1)
        yolov5_root_row.addWidget(self.yolov5_root_browse_btn)

        legacy_export_base_dir_row = QHBoxLayout()
        self.legacy_export_base_dir_edit = QLineEdit()
        self.legacy_export_base_dir_edit.setPlaceholderText("选择 Legacy YOLOv5 训练包基础目录")
        self.legacy_export_base_dir_edit.textChanged.connect(self._update_legacy_export_preview)
        self.legacy_export_base_dir_browse_btn = QPushButton("浏览")
        self.legacy_export_base_dir_browse_btn.clicked.connect(self._browse_legacy_export_base_dir)
        legacy_export_base_dir_row.addWidget(self.legacy_export_base_dir_edit, 1)
        legacy_export_base_dir_row.addWidget(self.legacy_export_base_dir_browse_btn)

        self.legacy_export_final_preview = QLineEdit()
        self.legacy_export_final_preview.setReadOnly(True)
        self.legacy_export_final_preview.setPlaceholderText("实际输出目录将自动显示在这里")
        self.legacy_export_final_preview.setStyleSheet(
            "QLineEdit { background-color: #f5f5f5; color: #333333; }"
        )

        legacy_weights_row = QHBoxLayout()
        self.legacy_weights_edit = QLineEdit("yolov5s.pt")
        self.legacy_weights_edit.setPlaceholderText("例如：yolov5s.pt 或外部 .pt 路径")
        self.legacy_weights_browse_btn = QPushButton("浏览外部权重")
        self.legacy_weights_browse_btn.clicked.connect(self._browse_legacy_weights)
        legacy_weights_row.addWidget(self.legacy_weights_edit, 1)
        legacy_weights_row.addWidget(self.legacy_weights_browse_btn)

        self.legacy_epochs_spin = QSpinBox()
        self.legacy_epochs_spin.setRange(1, 100000)
        self.legacy_epochs_spin.setValue(default_epochs)

        self.legacy_imgsz_spin = QSpinBox()
        self.legacy_imgsz_spin.setRange(32, 4096)
        self.legacy_imgsz_spin.setSingleStep(32)
        self.legacy_imgsz_spin.setValue(default_imgsz)

        self.legacy_batch_spin = QSpinBox()
        self.legacy_batch_spin.setRange(1, 4096)
        self.legacy_batch_spin.setValue(default_batch)

        self.legacy_device_combo = QComboBox()
        self.legacy_device_combo.setEditable(True)
        self.legacy_device_combo.addItems(["0", "cpu", "1"])
        self.legacy_device_combo.setCurrentText("0" if default_device == "auto" else default_device)

        self.legacy_workers_spin = QSpinBox()
        self.legacy_workers_spin.setRange(0, 128)
        self.legacy_workers_spin.setValue(default_workers)

        self.legacy_project_edit = QLineEdit(default_project)
        self.legacy_name_edit = QLineEdit(default_name)

        self.legacy_hint_label = QLabel(
            "建议：Legacy YOLOv5 训练包基础目录尽量选择为：\n"
            "1. yolov5 仓库内部目录，例如 yolov5/datasets\n"
            "2. yolov5 仓库同级目录，例如 yolov5 同级下的 datasets\n"
            "程序会自动按“基础目录 / dataset_dir_name”拼出最终输出目录。\n"
            "请不要把基础目录设置为 yolov5 根目录本身，也不要设置为 yolov5 的父目录。"
        )
        self.legacy_hint_label.setWordWrap(True)

        legacy_layout.addRow("生成训练脚本：", self.generate_legacy_script_checkbox)
        legacy_layout.addRow("生成 .bat：", self.generate_yolov5_bat_checkbox)
        legacy_layout.addRow("yolov5 根目录：", yolov5_root_row)
        legacy_layout.addRow("训练包基础目录：", legacy_export_base_dir_row)
        legacy_layout.addRow("实际输出目录：", self.legacy_export_final_preview)
        legacy_layout.addRow("老版权重：", legacy_weights_row)
        legacy_layout.addRow("epochs：", self.legacy_epochs_spin)
        legacy_layout.addRow("imgsz：", self.legacy_imgsz_spin)
        legacy_layout.addRow("batch：", self.legacy_batch_spin)
        legacy_layout.addRow("device：", self.legacy_device_combo)
        legacy_layout.addRow("workers：", self.legacy_workers_spin)
        legacy_layout.addRow("project：", self.legacy_project_edit)
        legacy_layout.addRow("name：", self.legacy_name_edit)
        legacy_layout.addRow("提示：", self.legacy_hint_label)

        # ===== 兼容旧逻辑 =====
        legacy_compat_group = QGroupBox("兼容旧版导出逻辑")
        legacy_compat_layout = QGridLayout(legacy_compat_group)

        self.generate_train_script_checkbox = QCheckBox("兼容旧字段：generate_train_script=True")
        self.generate_train_script_checkbox.setChecked(True)

        self.train_script_type_combo = QComboBox()
        self.train_script_type_combo.addItem("ultralytics", "ultralytics")
        self.train_script_type_combo.addItem("legacy_yolov5", "legacy_yolov5")

        legacy_compat_layout.addWidget(QLabel("是否生成训练脚本："), 0, 0)
        legacy_compat_layout.addWidget(self.generate_train_script_checkbox, 0, 1)
        legacy_compat_layout.addWidget(QLabel("默认 train_script_type："), 1, 0)
        legacy_compat_layout.addWidget(self.train_script_type_combo, 1, 1)

        root_layout.addWidget(target_group)
        root_layout.addWidget(dataset_group)
        root_layout.addWidget(self.ultra_group)
        root_layout.addWidget(self.legacy_group)
        root_layout.addWidget(legacy_compat_group)

        self.target_hint_label = QLabel("")
        self.target_hint_label.setWordWrap(True)
        root_layout.addWidget(self.target_hint_label)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self._on_accept)
        self.buttons.rejected.connect(self.reject)
        root_layout.addWidget(self.buttons)

        # 主体内容过长时启用滚动区域，避免窗口溢出屏幕
        self._wrap_content_in_scroll_area(root_layout)

    def _wrap_content_in_scroll_area(self, root_layout: QVBoxLayout) -> None:
        """
        将主体内容放入滚动区域，只保留底部 OK/Cancel 按钮固定显示。
        """
        if root_layout.count() <= 1:
            return

        # 最后一项是按钮区域，先取出来，保持按钮固定在底部
        button_item = root_layout.takeAt(root_layout.count() - 1)

        self.scroll_content = QWidget()
        content_layout = QVBoxLayout(self.scroll_content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(10)

        # 把原来 root_layout 里的主体内容全部移动到滚动内容区
        while root_layout.count() > 0:
            item = root_layout.takeAt(0)

            widget = item.widget()
            child_layout = item.layout()

            if widget is not None:
                content_layout.addWidget(widget)
            elif child_layout is not None:
                content_layout.addLayout(child_layout)

        content_layout.addStretch()

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.scroll_area.setWidget(self.scroll_content)

        # 滚动区域占主体空间
        root_layout.addWidget(self.scroll_area, 1)

        # 按钮区域重新放回底部，不参与滚动
        if button_item.widget() is not None:
            root_layout.addWidget(button_item.widget())
        elif button_item.layout() is not None:
            root_layout.addLayout(button_item.layout())

    def _browse_yolov5_root(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择 yolov5 仓库根目录")
        if folder:
            self.yolov5_root_edit.setText(folder)

    def _browse_legacy_export_base_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择 Legacy YOLOv5 训练包基础目录")
        if folder:
            self.legacy_export_base_dir_edit.setText(folder)

    def _browse_legacy_weights(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择老版 YOLOv5 权重",
            "",
            "PyTorch Model (*.pt)",
        )
        if path:
            self.legacy_weights_edit.setText(path)

    def _sanitize_dataset_dir_name(self, name: str) -> str:
        name = (name or "").strip()
        if not name:
            return ""
        invalid_chars = '<>:"/\\|?*'
        for ch in invalid_chars:
            name = name.replace(ch, "_")
        return name.strip(" .")

    def _build_legacy_final_export_dir(self) -> str:
        base_dir = self.legacy_export_base_dir_edit.text().strip()
        dataset_dir_name = self._sanitize_dataset_dir_name(self.dataset_dir_name_edit.text())

        if not base_dir or not dataset_dir_name:
            return ""

        try:
            final_path = Path(base_dir) / dataset_dir_name
            return str(final_path)
        except Exception:
            return ""

    def _update_legacy_export_preview(self) -> None:
        final_dir = self._build_legacy_final_export_dir()
        self.legacy_export_final_preview.setText(final_dir)

    def _update_target_ui(self) -> None:
        target = self.export_target_combo.currentData()

        ultra_enabled = target in (self.EXPORT_TARGET_ULTRA, self.EXPORT_TARGET_BOTH)
        legacy_enabled = target in (self.EXPORT_TARGET_LEGACY, self.EXPORT_TARGET_BOTH)

        self.ultra_group.setVisible(ultra_enabled)
        self.legacy_group.setVisible(legacy_enabled)

        if target == self.EXPORT_TARGET_ULTRA:
            self.target_hint_label.setText(
                "当前将导出 Ultralytics 训练包，可直接用于 YOLOv8 / YOLOv5u / YOLO11。"
            )
            idx = self.train_script_type_combo.findData("ultralytics")
            if idx >= 0:
                self.train_script_type_combo.setCurrentIndex(idx)

        elif target == self.EXPORT_TARGET_LEGACY:
            self.target_hint_label.setText(
                "当前将导出 Legacy YOLOv5 训练包。软件内不直接训练老版，仅生成外部可运行脚本。"
            )
            idx = self.train_script_type_combo.findData("legacy_yolov5")
            if idx >= 0:
                self.train_script_type_combo.setCurrentIndex(idx)

        else:
            self.target_hint_label.setText(
                "当前将同时导出 Ultralytics 和 Legacy YOLOv5 两种训练包。"
            )

    def _on_accept(self) -> None:
        dataset_dir_name = self._sanitize_dataset_dir_name(self.dataset_dir_name_edit.text())
        if not dataset_dir_name:
            self.dataset_dir_name_edit.setFocus()
            return
        self.dataset_dir_name_edit.setText(dataset_dir_name)

        target = self.export_target_combo.currentData()
        if target in (self.EXPORT_TARGET_LEGACY, self.EXPORT_TARGET_BOTH):
            if self.generate_legacy_script_checkbox.isChecked():
                yolov5_root = self.yolov5_root_edit.text().strip()
                if not yolov5_root:
                    self.yolov5_root_edit.setFocus()
                    return

                legacy_export_base_dir = self.legacy_export_base_dir_edit.text().strip()
                if not legacy_export_base_dir:
                    self.legacy_export_base_dir_edit.setFocus()
                    return

                final_dir = self._build_legacy_final_export_dir()
                if not final_dir:
                    self.legacy_export_base_dir_edit.setFocus()
                    return

        self.accept()

    def get_options(self) -> dict:
        export_target = self.export_target_combo.currentData()

        train_script_type = self.train_script_type_combo.currentData()
        train_model = self.ultra_model_edit.text().strip() or self.default_train_model
        train_epochs = int(self.ultra_epochs_spin.value())
        train_imgsz = int(self.ultra_imgsz_spin.value())
        train_batch = int(self.ultra_batch_spin.value())
        train_device = self.ultra_device_combo.currentText().strip()
        train_workers = int(self.ultra_workers_spin.value())
        train_project = self.ultra_project_edit.text().strip()
        train_name = self.ultra_name_edit.text().strip()

        dataset_dir_name = self._sanitize_dataset_dir_name(self.dataset_dir_name_edit.text())
        legacy_export_final_dir = self._build_legacy_final_export_dir()

        return {
            # 通用
            "export_target": export_target,
            "dataset_dir_name": dataset_dir_name,
            "val_ratio": float(self.val_ratio_spin.value()),
            "split_seed": int(self.split_seed_spin.value()),

            # 兼容旧字段
            "generate_train_script": bool(self.generate_train_script_checkbox.isChecked()),
            "train_script_type": train_script_type,
            "train_model": train_model,
            "train_epochs": train_epochs,
            "train_imgsz": train_imgsz,
            "train_batch": train_batch,
            "train_device": train_device,
            "train_workers": train_workers,
            "train_project": train_project,
            "train_name": train_name,

            # Ultralytics 导出包
            "generate_ultralytics_script": bool(self.generate_ultralytics_script_checkbox.isChecked()),
            "ultra_model": self.ultra_model_edit.text().strip(),
            "ultra_epochs": int(self.ultra_epochs_spin.value()),
            "ultra_imgsz": int(self.ultra_imgsz_spin.value()),
            "ultra_batch": int(self.ultra_batch_spin.value()),
            "ultra_device": self.ultra_device_combo.currentText().strip(),
            "ultra_workers": int(self.ultra_workers_spin.value()),
            "ultra_project": self.ultra_project_edit.text().strip(),
            "ultra_name": self.ultra_name_edit.text().strip(),

            # Legacy YOLOv5 导出包
            "generate_legacy_script": bool(self.generate_legacy_script_checkbox.isChecked()),
            "generate_yolov5_bat": bool(self.generate_yolov5_bat_checkbox.isChecked()),
            "yolov5_root": self.yolov5_root_edit.text().strip(),
            "legacy_export_base_dir": self.legacy_export_base_dir_edit.text().strip(),
            "legacy_export_dir": legacy_export_final_dir,
            "legacy_weights": self.legacy_weights_edit.text().strip(),
            "legacy_epochs": int(self.legacy_epochs_spin.value()),
            "legacy_imgsz": int(self.legacy_imgsz_spin.value()),
            "legacy_batch": int(self.legacy_batch_spin.value()),
            "legacy_device": self.legacy_device_combo.currentText().strip(),
            "legacy_workers": int(self.legacy_workers_spin.value()),
            "legacy_project": self.legacy_project_edit.text().strip(),
            "legacy_name": self.legacy_name_edit.text().strip(),
        }