from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
)


class ImportYoloDatasetDialog(QDialog):
    """
    导入现有 YOLO 数据集 对话框

    当前版本支持：
    1. 选择外部 YOLO 数据集根目录
    2. 选择是否导入 train / val
    3. 选择是否用外部 dataset.yaml 覆盖当前项目类别
    4. 展示导入前结构检测结果
    """

    def __init__(
        self,
        default_dataset_root: str = "",
        default_import_train: bool = True,
        default_import_val: bool = True,
        default_overwrite_class_names: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("导入现有 YOLO 数据集")
        self.resize(800, 560)

        self._inspect_result: dict | None = None

        self._init_ui(
            default_dataset_root=default_dataset_root,
            default_import_train=default_import_train,
            default_import_val=default_import_val,
            default_overwrite_class_names=default_overwrite_class_names,
        )

    def _init_ui(
        self,
        default_dataset_root: str,
        default_import_train: bool,
        default_import_val: bool,
        default_overwrite_class_names: bool,
    ) -> None:
        root_layout = QVBoxLayout(self)

        header_label = QLabel(
            "说明：\n"
            "1. 此功能用于把外部已有的 YOLO 数据集导入到当前项目中。\n"
            "2. 推荐选择数据集根目录，目录中通常包含 images/train、images/val、labels/train、labels/val、dataset.yaml。\n"
            "3. 导入后，图片会进入当前项目 images 目录，标签会进入当前项目 labels 目录。\n"
            "4. 建议先点击“检测结构”，确认布局和类别无误后再导入。"
        )
        header_label.setWordWrap(True)
        root_layout.addWidget(header_label)

        dataset_group = QGroupBox("外部 YOLO 数据集")
        dataset_layout = QFormLayout(dataset_group)

        dataset_root_row = QHBoxLayout()
        self.dataset_root_edit = QLineEdit(default_dataset_root)
        self.dataset_root_edit.setPlaceholderText("请选择外部 YOLO 数据集根目录")
        self.dataset_root_browse_btn = QPushButton("浏览")
        self.dataset_root_browse_btn.clicked.connect(self._browse_dataset_root)
        dataset_root_row.addWidget(self.dataset_root_edit, 1)
        dataset_root_row.addWidget(self.dataset_root_browse_btn)

        inspect_row = QHBoxLayout()
        self.inspect_btn = QPushButton("检测结构")
        self.inspect_btn.clicked.connect(self._emit_inspect_requested)
        inspect_row.addStretch()
        inspect_row.addWidget(self.inspect_btn)

        dataset_layout.addRow("数据集根目录：", dataset_root_row)
        dataset_layout.addRow("", inspect_row)

        options_group = QGroupBox("导入选项")
        options_layout = QFormLayout(options_group)

        self.import_train_checkbox = QCheckBox("导入 train")
        self.import_train_checkbox.setChecked(default_import_train)

        self.import_val_checkbox = QCheckBox("导入 val")
        self.import_val_checkbox.setChecked(default_import_val)

        self.overwrite_class_names_checkbox = QCheckBox("使用外部 dataset.yaml 覆盖当前项目类别")
        self.overwrite_class_names_checkbox.setChecked(default_overwrite_class_names)

        self.keep_current_class_names_hint = QLabel(
            "提示：如果当前项目已经有类别定义，而外部数据集类别顺序不同，"
            "直接覆盖可能影响现有项目的一致性。"
        )
        self.keep_current_class_names_hint.setWordWrap(True)

        options_layout.addRow("导入 train：", self.import_train_checkbox)
        options_layout.addRow("导入 val：", self.import_val_checkbox)
        options_layout.addRow("覆盖当前类别：", self.overwrite_class_names_checkbox)
        options_layout.addRow("注意：", self.keep_current_class_names_hint)

        inspect_group = QGroupBox("结构检测结果")
        inspect_layout = QVBoxLayout(inspect_group)

        self.inspect_result_text = QTextEdit()
        self.inspect_result_text.setReadOnly(True)
        self.inspect_result_text.setPlaceholderText("点击“检测结构”后，这里会显示数据集布局、类别、图片数量等信息。")
        inspect_layout.addWidget(self.inspect_result_text)

        layout_group = QGroupBox("推荐目录结构")
        layout_group_layout = QVBoxLayout(layout_group)

        layout_hint = QLabel(
            "推荐结构示例：\n\n"
            "dataset/\n"
            "  images/\n"
            "    train/\n"
            "    val/\n"
            "  labels/\n"
            "    train/\n"
            "    val/\n"
            "  dataset.yaml\n"
        )
        layout_hint.setWordWrap(True)
        layout_group_layout.addWidget(layout_hint)

        root_layout.addWidget(dataset_group)
        root_layout.addWidget(options_group)
        root_layout.addWidget(inspect_group)
        root_layout.addWidget(layout_group)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self._on_accept)
        self.buttons.rejected.connect(self.reject)
        root_layout.addWidget(self.buttons)

    def _browse_dataset_root(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择外部 YOLO 数据集根目录")
        if folder:
            self.dataset_root_edit.setText(folder)

    def _emit_inspect_requested(self) -> None:
        parent = self.parent()
        if parent is None:
            return

        dataset_root = self.dataset_root_edit.text().strip()
        if not dataset_root:
            self.dataset_root_edit.setFocus()
            return

        inspect_handler = getattr(parent, "_handle_import_dataset_inspect_request", None)
        if callable(inspect_handler):
            inspect_handler(self)

    def set_inspect_result(self, result: dict | None) -> None:
        self._inspect_result = result

        if not result:
            self.inspect_result_text.clear()
            return

        class_names = result.get("class_names", []) or []
        class_names_text = ", ".join(str(x) for x in class_names) if class_names else "(未检测到类别信息)"

        lines = [
            f"数据集根目录: {result.get('dataset_root', '')}",
            f"布局类型: {result.get('layout_type', '')}",
            f"dataset.yaml: {'有' if result.get('has_dataset_yaml', False) else '无'}",
            f"类别数: {result.get('class_count', 0)}",
            f"类别名: {class_names_text}",
            f"has_train: {result.get('has_train', False)}",
            f"has_val: {result.get('has_val', False)}",
            f"train 图片数: {result.get('train_image_count', 0)}",
            f"val 图片数: {result.get('val_image_count', 0)}",
            f"flat 图片数: {result.get('flat_image_count', 0)}",
        ]

        self.inspect_result_text.setPlainText("\n".join(lines))

    def get_inspect_result(self) -> dict | None:
        return self._inspect_result

    def _on_accept(self) -> None:
        dataset_root = self.dataset_root_edit.text().strip()
        if not dataset_root:
            self.dataset_root_edit.setFocus()
            return

        if not self.import_train_checkbox.isChecked() and not self.import_val_checkbox.isChecked():
            self.import_train_checkbox.setFocus()
            return

        self.accept()

    def get_options(self) -> dict:
        return {
            "dataset_root": self.dataset_root_edit.text().strip(),
            "import_train": bool(self.import_train_checkbox.isChecked()),
            "import_val": bool(self.import_val_checkbox.isChecked()),
            "overwrite_class_names": bool(self.overwrite_class_names_checkbox.isChecked()),
        }