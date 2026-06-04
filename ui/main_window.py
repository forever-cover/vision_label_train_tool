from core.import_yolo_dataset_worker import ImportYoloDatasetWorker
from ui.import_yolo_dataset_log_dialog import ImportYoloDatasetLogDialog
from ui.import_yolo_dataset_dialog import ImportYoloDatasetDialog
from ui.export_dataset_dialog import ExportDatasetDialog
from pathlib import Path
from typing import Any
import re
import locale
from PySide6.QtCore import QObject, QProcess, QSettings, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.dataset_manager import DatasetManager
from core.env_manager import EnvManager
from core.export_worker import ExportWorker
from core.export_manager import ExportManager
from core.model_manager import ModelManager
from core.prelabel_worker import PrelabelWorker
from core.batch_review_worker import BatchReviewWorker
from core.project_manager import ProjectManager
from core.train_manager import TrainManager
from ui.canvas_widget import CanvasWidget
from ui.install_dialog import InstallDialog
from ui.export_dialog import ExportDialog
from ui.export_log_dialog import ExportLogDialog
from ui.prelabel_dialog import PrelabelDialog
from ui.train_config_dialog import TrainConfigDialog
from ui.train_log_dialog import TrainLogDialog
from ui.video_extract_dialog import VideoExtractDialog
from ui.roi_draw_dialog import RoiDrawDialog
from ui.roi_crop_dialog import RoiCropDialog
from ui.rename_shuffle_dialog import RenameShuffleDialog
from ui.dataset_check_dialog import DatasetCheckDialog
from ui.data_wizard_dialog import DataWizardDialog
from ui.dataset_stats_dialog import DatasetStatsDialog
from ui.low_quality_cleanup_dialog import LowQualityCleanupDialog
from ui.prelabel_review_dialog import PrelabelReviewDialog
from ui.model_version_dialog import ModelVersionDialog
from ui.project_package_dialog import ProjectPackageDialog


class EnvironmentStatusWorker(QObject):
    finished = Signal(dict)
    error = Signal(str)

    def __init__(self, env_manager: EnvManager) -> None:
        super().__init__()
        self.env_manager = env_manager

    def run(self) -> None:
        try:
            env_info = self.env_manager.get_environment_status()
            self.finished.emit(env_info)
        except Exception as e:
            self.error.emit(str(e))

class MainWindow(QMainWindow):
    SETTINGS_ORG = "vision_label_train_tool"
    SETTINGS_APP = "vision_label_train_tool"
    IMAGE_FILTER_ALL = "all"
    IMAGE_FILTER_UNLABELED = "unlabeled"
    IMAGE_FILTER_PRELABELED = "prelabeled"
    IMAGE_FILTER_COMPLETED = "completed"

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("图像标注与训练一体化软件 - V_4.0")
        self.resize(1600, 950)
        self.setMinimumSize(1200, 700)

        self.settings = QSettings(self.SETTINGS_ORG, self.SETTINGS_APP)

        self.project_manager = ProjectManager()
        self.dataset_manager: DatasetManager | None = None
        self.train_manager: TrainManager | None = None
        self.env_manager = EnvManager()

        self.current_image_path: Path | None = None
        self.class_names: list[str] = []
        self.auto_save_enabled = True
        self.image_status_index: dict[str, str] = {}

        self.train_process: QProcess | None = None
        self.train_log_dialog: TrainLogDialog | None = None
        self.last_train_spec: dict[str, Any] | None = None

        self.prelabel_thread: QThread | None = None
        self.prelabel_worker: PrelabelWorker | None = None

        self.batch_review_thread: QThread | None = None
        self.batch_review_worker: BatchReviewWorker | None = None

        self.export_thread: QThread | None = None
        self.export_worker: ExportWorker | None = None
        self.export_log_dialog: ExportLogDialog | None = None

        self.import_dataset_thread: QThread | None = None
        self.import_dataset_worker: ImportYoloDatasetWorker | None = None
        self.import_dataset_log_dialog: ImportYoloDatasetLogDialog | None = None
        self.pending_import_options: dict[str, Any] | None = None
        self.pending_import_inspect_result: dict[str, Any] | None = None

        self.env_status_thread: QThread | None = None
        self.env_status_worker: EnvironmentStatusWorker | None = None

        self._init_ui()
        self._init_menu()
        self._init_shortcuts()
        self._connect_signals()
        self._restore_window_layout()
        self.update_mode_label()
        self.env_status_label.setText("环境：待检测...")
        self.env_status_label.setToolTip("软件已启动，环境检测将在后台进行。")
        QTimer.singleShot(1000, self.refresh_environment_status)

    def _init_ui(self) -> None:
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(10)

        top_bar = QFrame()
        top_bar.setFrameShape(QFrame.StyledPanel)
        top_bar.setStyleSheet(
            """
            QFrame {
                background-color: #f7f7f7;
                border: 1px solid #dcdcdc;
                border-radius: 6px;
            }
            """
        )
        top_bar_layout = QHBoxLayout(top_bar)
        top_bar_layout.setContentsMargins(12, 8, 12, 8)

        self.info_label = QLabel("当前未打开任何项目")
        self.info_label.setStyleSheet("font-size: 18px; font-weight: 600; border: none;")
        top_bar_layout.addWidget(self.info_label)
        top_bar_layout.addStretch()

        self.install_env_button = QPushButton("一键安装/修复 Ultralytics 环境")
        self.install_env_button.setStyleSheet(
            """
            QPushButton {
                padding: 6px 12px;
                font-size: 13px;
                font-weight: 500;
            }
            """
        )
        self.install_env_button.clicked.connect(self.install_or_repair_environment)
        top_bar_layout.addWidget(self.install_env_button)

        self.confirm_all_review_top_btn = QPushButton("一键全部审核")
        self.confirm_all_review_top_btn.setToolTip("将当前项目中所有预标注 A 框一键审核确认成 M 框")
        self.confirm_all_review_top_btn.setStyleSheet(
            """
            QPushButton {
                padding: 6px 12px;
                font-size: 13px;
                font-weight: 600;
            }
            """
        )
        self.confirm_all_review_top_btn.clicked.connect(self.confirm_all_prelabeled_images)
        top_bar_layout.addWidget(self.confirm_all_review_top_btn)

        main_layout.addWidget(top_bar)

        self.main_splitter = QSplitter(Qt.Horizontal)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setOpaqueResize(True)
        self.main_splitter.setHandleWidth(4)

        left_widget = QFrame()
        left_widget.setFrameShape(QFrame.StyledPanel)
        left_widget.setStyleSheet(
            """
            QFrame {
                background-color: #fafafa;
                border: 1px solid #dcdcdc;
                border-radius: 6px;
            }
            QLabel, QCheckBox {
                border: none;
                font-size: 13px;
            }
            QTextEdit, QListWidget {
                background-color: white;
                border: 1px solid #d0d0d0;
                border-radius: 4px;
                font-size: 14px;
            }
            """
        )
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(8, 8, 8, 8)
        left_layout.setSpacing(8)

        self.left_splitter = QSplitter(Qt.Vertical)
        self.left_splitter.setChildrenCollapsible(False)
        self.left_splitter.setOpaqueResize(True)
        self.left_splitter.setHandleWidth(4)

        project_block = QFrame()
        project_block_layout = QVBoxLayout(project_block)
        project_block_layout.setContentsMargins(4, 4, 4, 4)
        project_block_layout.setSpacing(8)

        project_title = QLabel("项目基本信息")
        project_title.setStyleSheet("font-size: 15px; font-weight: 600;")

        self.project_info_text = QTextEdit()
        self.project_info_text.setReadOnly(True)
        self.project_info_text.setPlaceholderText("项目基本信息将在这里显示")
        self.project_info_text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.project_info_text.setStyleSheet(
            """
            QTextEdit {
                background-color: white;
                border: 1px solid #d0d0d0;
                border-radius: 4px;
                font-size: 12px;
                line-height: 1.2;
                padding: 4px;
            }
            """
        )

        project_block_layout.addWidget(project_title)
        project_block_layout.addWidget(self.project_info_text)

        class_block = QFrame()
        class_block_layout = QVBoxLayout(class_block)
        class_block_layout.setContentsMargins(4, 4, 4, 4)
        class_block_layout.setSpacing(8)

        class_title = QLabel("类别列表")
        class_title.setStyleSheet("font-size: 15px; font-weight: 600;")

        self.current_class_label = QLabel("当前类别：未选择")
        self.current_class_label.setStyleSheet("font-size: 13px; color: #444444;")

        self.class_list_widget = QListWidget()
        self.class_list_widget.itemClicked.connect(self.on_class_item_clicked)

        class_block_layout.addWidget(class_title)
        class_block_layout.addWidget(self.current_class_label)
        class_block_layout.addWidget(self.class_list_widget)

        image_block = QFrame()
        image_block_layout = QVBoxLayout(image_block)
        image_block_layout.setContentsMargins(4, 4, 4, 4)
        image_block_layout.setSpacing(8)

        image_list_title = QLabel("图片列表")
        image_list_title.setStyleSheet("font-size: 15px; font-weight: 600;")

        image_filter_row = QHBoxLayout()
        self.image_count_label = QLabel("共 0 张图片")
        self.image_count_label.setStyleSheet("font-size: 13px; color: #666666;")

        self.image_filter_label = QLabel("筛选：")
        self.image_filter_label.setStyleSheet("font-size: 13px; color: #444444;")

        self.image_filter_combo = QComboBox()
        self.image_filter_combo.addItem("全部", self.IMAGE_FILTER_ALL)
        self.image_filter_combo.addItem("未标注", self.IMAGE_FILTER_UNLABELED)
        self.image_filter_combo.addItem("已预标注", self.IMAGE_FILTER_PRELABELED)
        self.image_filter_combo.addItem("已人工完成", self.IMAGE_FILTER_COMPLETED)
        self.image_filter_combo.currentIndexChanged.connect(self.refresh_image_list)

        image_filter_row.addWidget(self.image_count_label)
        image_filter_row.addStretch()
        image_filter_row.addWidget(self.image_filter_label)
        image_filter_row.addWidget(self.image_filter_combo)

        image_confirm_row = QHBoxLayout()
        self.confirm_current_auto_btn = QPushButton("确认当前预标注")
        self.confirm_current_auto_btn.setToolTip("将当前图片中的 A 框确认成 M 框")
        self.confirm_current_auto_btn.clicked.connect(self.confirm_current_image_auto_boxes)
        self.confirm_all_auto_btn = QPushButton("一键全部审核")
        self.confirm_all_auto_btn.setToolTip("将项目中所有预标注 A 框一键审核确认成 M 框")
        self.confirm_all_auto_btn.clicked.connect(self.confirm_all_prelabeled_images)
        image_confirm_row.addWidget(self.confirm_current_auto_btn)
        image_confirm_row.addWidget(self.confirm_all_auto_btn)

        self.image_list_widget = QListWidget()
        self.image_list_widget.itemClicked.connect(self.on_image_item_clicked)
        self.image_list_widget.setMinimumWidth(280)

        image_block_layout.addWidget(image_list_title)
        image_block_layout.addLayout(image_filter_row)
        image_block_layout.addLayout(image_confirm_row)
        image_block_layout.addWidget(self.image_list_widget)

        self.left_splitter.addWidget(project_block)
        self.left_splitter.addWidget(class_block)
        self.left_splitter.addWidget(image_block)
        self.left_splitter.setStretchFactor(0, 1)
        self.left_splitter.setStretchFactor(1, 1)
        self.left_splitter.setStretchFactor(2, 2)
        self.left_splitter.setSizes([260, 180, 420])

        left_layout.addWidget(self.left_splitter)

        right_widget = QFrame()
        right_widget.setFrameShape(QFrame.StyledPanel)
        right_widget.setStyleSheet(
            """
            QFrame {
                background-color: #fafafa;
                border: 1px solid #dcdcdc;
                border-radius: 6px;
            }
            QLabel {
                border: none;
            }
            """
        )
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(10, 10, 10, 10)
        right_layout.setSpacing(10)

        image_panel_title = QLabel("标注工作区")
        image_panel_title.setStyleSheet("font-size: 15px; font-weight: 600;")

        self.image_name_label = QLabel("当前未选择图片")
        self.image_name_label.setAlignment(Qt.AlignCenter)
        self.image_name_label.setStyleSheet(
            """
            font-size: 15px;
            font-weight: 500;
            padding: 6px;
            background-color: #f2f2f2;
            border: 1px solid #d8d8d8;
            border-radius: 4px;
            """
        )

        self.canvas_widget = CanvasWidget()
        self.canvas_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        right_layout.addWidget(image_panel_title)
        right_layout.addWidget(self.image_name_label)
        right_layout.addWidget(self.canvas_widget, 1)

        self.main_splitter.addWidget(left_widget)
        self.main_splitter.addWidget(right_widget)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([360, 1240])

        main_layout.addWidget(self.main_splitter, 1)

        bottom_bar = QFrame()
        bottom_bar.setFrameShape(QFrame.StyledPanel)
        bottom_bar.setStyleSheet(
            """
            QFrame {
                background-color: #f7f7f7;
                border: 1px solid #dcdcdc;
                border-radius: 6px;
            }
            QLabel {
                border: none;
                font-size: 13px;
                color: #333333;
            }
            """
        )
        bottom_layout = QHBoxLayout(bottom_bar)
        bottom_layout.setContentsMargins(12, 6, 12, 6)

        self.mode_label = QLabel("模式：画框")
        self.autosave_label = QLabel("自动保存：开启")
        self.env_status_label = QLabel("环境：检测中...")
        self.resolution_label = QLabel("分辨率：-")
        self.mouse_pos_label = QLabel("鼠标位置：(-, -)")

        self.mode_label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        self.autosave_label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        self.resolution_label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        self.mouse_pos_label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        self.env_status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.env_status_label.setMinimumWidth(120)
        self.env_status_label.setMaximumWidth(520)

        bottom_layout.addWidget(self.mode_label)
        bottom_layout.addSpacing(20)
        bottom_layout.addWidget(self.autosave_label)
        bottom_layout.addSpacing(20)
        bottom_layout.addWidget(self.env_status_label, 1)
        bottom_layout.addStretch()
        bottom_layout.addWidget(self.resolution_label)
        bottom_layout.addSpacing(20)
        bottom_layout.addWidget(self.mouse_pos_label)

        main_layout.addWidget(bottom_bar)

    def _init_menu(self) -> None:
        menu_bar = self.menuBar()

        file_menu = menu_bar.addMenu("文件")

        self.new_project_action = QAction("新建项目", self)
        self.new_project_action.triggered.connect(self.create_new_project)
        file_menu.addAction(self.new_project_action)

        self.open_project_action = QAction("打开项目", self)
        self.open_project_action.triggered.connect(self.open_project)
        file_menu.addAction(self.open_project_action)

        self.import_images_action = QAction("导入图片", self)
        self.import_images_action.triggered.connect(self.import_images)
        file_menu.addAction(self.import_images_action)

        self.import_folder_action = QAction("导入文件夹", self)
        self.import_folder_action.triggered.connect(self.import_image_folder)
        file_menu.addAction(self.import_folder_action)

        self.import_existing_yolo_dataset_action = QAction("导入现有 YOLO 数据集", self)
        self.import_existing_yolo_dataset_action.triggered.connect(self.import_existing_yolo_dataset)
        file_menu.addAction(self.import_existing_yolo_dataset_action)

        annotation_menu = menu_bar.addMenu("标注")

        self.save_current_action = QAction("保存当前图片标注", self)
        self.save_current_action.triggered.connect(self.save_current_annotations)
        annotation_menu.addAction(self.save_current_action)

        self.remove_last_action = QAction("删除最后一个框", self)
        self.remove_last_action.triggered.connect(self.remove_last_annotation)
        annotation_menu.addAction(self.remove_last_action)

        self.delete_selected_action = QAction("删除当前选择的框", self)
        self.delete_selected_action.triggered.connect(self.delete_selected_annotation)
        annotation_menu.addAction(self.delete_selected_action)

        self.clear_boxes_action = QAction("清空当前图片标注", self)
        self.clear_boxes_action.triggered.connect(self.clear_current_annotations)
        annotation_menu.addAction(self.clear_boxes_action)

        self.copy_prev_action = QAction("复制上一张标注", self)
        self.copy_prev_action.triggered.connect(self.copy_previous_image_annotations)
        annotation_menu.addAction(self.copy_prev_action)

        self.delete_all_auto_action = QAction("删除当前图片所有 auto 框", self)
        self.delete_all_auto_action.triggered.connect(self.delete_current_image_all_auto_boxes)
        annotation_menu.addAction(self.delete_all_auto_action)

        self.undo_action = QAction("撤销", self)
        self.undo_action.triggered.connect(self.undo_current_image_annotations)
        annotation_menu.addAction(self.undo_action)

        self.redo_action = QAction("重做", self)
        self.redo_action.triggered.connect(self.redo_current_image_annotations)
        annotation_menu.addAction(self.redo_action)

        self.toggle_mode_action = QAction("切换画框/选择模式", self)
        self.toggle_mode_action.triggered.connect(self.toggle_canvas_mode)
        annotation_menu.addAction(self.toggle_mode_action)

        browse_menu = menu_bar.addMenu("浏览")

        self.prev_image_action = QAction("上一张图片", self)
        self.prev_image_action.triggered.connect(self.goto_prev_image)
        browse_menu.addAction(self.prev_image_action)

        self.next_image_action = QAction("下一张图片", self)
        self.next_image_action.triggered.connect(self.goto_next_image)
        browse_menu.addAction(self.next_image_action)

        train_menu = menu_bar.addMenu("训练")

        self.train_config_action = QAction("训练参数设置", self)
        self.train_config_action.triggered.connect(self.configure_training)
        train_menu.addAction(self.train_config_action)

        self.export_dataset_action = QAction("导出 YOLO 数据集", self)
        self.export_dataset_action.triggered.connect(self.export_yolo_dataset)
        train_menu.addAction(self.export_dataset_action)

        self.start_train_action = QAction("开始 YOLO 训练", self)
        self.start_train_action.triggered.connect(self.start_yolo_training)
        train_menu.addAction(self.start_train_action)

        self.prelabel_action = QAction("模型预标注", self)
        self.prelabel_action.triggered.connect(self.start_prelabel)
        train_menu.addAction(self.prelabel_action)

        self.sync_model_action = QAction("同步最新训练结果到项目模型", self)
        self.sync_model_action.triggered.connect(lambda: self.sync_latest_training_outputs(silent=False))
        train_menu.addAction(self.sync_model_action)

        self.import_external_model_action = QAction("导入外部模型到当前项目", self)
        self.import_external_model_action.triggered.connect(self.import_external_model_to_project)
        train_menu.addAction(self.import_external_model_action)

        self.export_model_action = QAction("模型导出", self)
        self.export_model_action.triggered.connect(self.export_model_dialog)
        train_menu.addAction(self.export_model_action)

        self._init_preprocess_menu()

        help_menu = menu_bar.addMenu("帮助")
        self.shortcuts_help_action = QAction("快捷键说明", self)
        self.shortcuts_help_action.triggered.connect(self.show_shortcuts_help)
        help_menu.addAction(self.shortcuts_help_action)

        env_menu = menu_bar.addMenu("环境")

        self.install_env_action = QAction("一键安装/修复 Ultralytics 环境", self)
        self.install_env_action.triggered.connect(self.install_or_repair_environment)
        env_menu.addAction(self.install_env_action)

        self.refresh_env_action = QAction("刷新环境状态", self)
        self.refresh_env_action.triggered.connect(self.refresh_environment_status)
        env_menu.addAction(self.refresh_env_action)


    def _init_preprocess_menu(self) -> None:
        """初始化数据处理菜单。"""
        preprocess_menu = self.menuBar().addMenu("数据处理")

        self.data_wizard_action = QAction("数据制作向导", self)
        self.data_wizard_action.triggered.connect(self.open_data_wizard_dialog)
        preprocess_menu.addAction(self.data_wizard_action)
        preprocess_menu.addSeparator()

        self.video_extract_action = QAction("视频抽帧", self)
        self.video_extract_action.triggered.connect(self.open_video_extract_dialog)
        preprocess_menu.addAction(self.video_extract_action)

        self.roi_draw_action = QAction("绘制 / 编辑 ROI", self)
        self.roi_draw_action.triggered.connect(self.open_roi_draw_dialog)
        preprocess_menu.addAction(self.roi_draw_action)

        self.roi_crop_action = QAction("ROI 批量裁剪图片", self)
        self.roi_crop_action.triggered.connect(self.open_roi_crop_dialog)
        preprocess_menu.addAction(self.roi_crop_action)

        self.rename_shuffle_action = QAction("图片打乱与重命名", self)
        self.rename_shuffle_action.triggered.connect(self.open_rename_shuffle_dialog)
        preprocess_menu.addAction(self.rename_shuffle_action)

        self.dataset_check_action = QAction("数据集质量检查", self)
        self.dataset_check_action.triggered.connect(self.open_dataset_check_dialog)
        preprocess_menu.addAction(self.dataset_check_action)

        preprocess_menu.addSeparator()

        self.dataset_stats_action = QAction("数据集统计可视化", self)
        self.dataset_stats_action.triggered.connect(self.open_dataset_stats_dialog)
        preprocess_menu.addAction(self.dataset_stats_action)

        self.low_quality_cleanup_action = QAction("低质量数据清理", self)
        self.low_quality_cleanup_action.triggered.connect(self.open_low_quality_cleanup_dialog)
        preprocess_menu.addAction(self.low_quality_cleanup_action)

        self.prelabel_review_action = QAction("预标注审核增强", self)
        self.prelabel_review_action.triggered.connect(self.open_prelabel_review_dialog)
        preprocess_menu.addAction(self.prelabel_review_action)

        preprocess_menu.addSeparator()

        self.model_version_action = QAction("模型版本管理", self)
        self.model_version_action.triggered.connect(self.open_model_version_dialog)
        preprocess_menu.addAction(self.model_version_action)

        self.project_package_action = QAction("项目打包 / 迁移", self)
        self.project_package_action.triggered.connect(self.open_project_package_dialog)
        preprocess_menu.addAction(self.project_package_action)

    def _get_current_project_dir_for_preprocess(self) -> str:
        """获取当前项目根目录，供数据处理模块写入/导入使用。"""
        project_data = self.project_manager.current_project if self.project_manager is not None else None
        if project_data:
            project_root = str(project_data.get("project_root", "") or "").strip()
            if project_root:
                return project_root

        if hasattr(self, "project_dir") and self.project_dir:
            return str(self.project_dir)

        if hasattr(self, "current_project_dir") and self.current_project_dir:
            return str(self.current_project_dir)

        if hasattr(self, "project") and self.project is not None:
            for attr in ("project_dir", "root_dir", "path", "root_path"):
                if hasattr(self.project, attr):
                    value = getattr(self.project, attr)
                    if value:
                        return str(value)

        return ""

    def _get_current_image_path_for_preprocess(self) -> str:
        """获取当前画布图片路径，供 ROI 绘制窗口默认打开当前图片。"""
        if self.current_image_path is not None:
            return str(self.current_image_path)

        if self.dataset_manager is not None:
            item = self.image_list_widget.currentItem()
            if item is not None:
                image_name = item.data(Qt.UserRole)
                if image_name:
                    try:
                        image_path = self.dataset_manager.get_image_path(str(image_name))
                        if image_path.exists():
                            return str(image_path)
                    except Exception:
                        pass

        return ""

    def open_data_wizard_dialog(self) -> None:
        dlg = DataWizardDialog(
            self,
            project_dir=self._get_current_project_dir_for_preprocess(),
            current_image_path=self._get_current_image_path_for_preprocess(),
            class_names=self.class_names[:],
        )
        dlg.exec()
        self._refresh_after_preprocess_if_needed()

    def open_video_extract_dialog(self) -> None:
        dlg = VideoExtractDialog(self, project_dir=self._get_current_project_dir_for_preprocess())
        dlg.exec()
        self._refresh_after_preprocess_if_needed()

    def open_roi_draw_dialog(self) -> None:
        dlg = RoiDrawDialog(
            self,
            project_dir=self._get_current_project_dir_for_preprocess(),
            current_image_path=self._get_current_image_path_for_preprocess(),
        )
        dlg.exec()

    def open_roi_crop_dialog(self) -> None:
        dlg = RoiCropDialog(self, project_dir=self._get_current_project_dir_for_preprocess())
        dlg.exec()
        self._refresh_after_preprocess_if_needed()

    def open_rename_shuffle_dialog(self) -> None:
        dlg = RenameShuffleDialog(self, project_dir=self._get_current_project_dir_for_preprocess())
        dlg.exec()
        self._refresh_after_preprocess_if_needed()

    def open_dataset_check_dialog(self) -> None:
        dlg = DatasetCheckDialog(
            self,
            project_dir=self._get_current_project_dir_for_preprocess(),
            class_names=self.class_names[:],
        )
        dlg.exec()

    def open_dataset_stats_dialog(self) -> None:
        dlg = DatasetStatsDialog(
            self,
            project_dir=self._get_current_project_dir_for_preprocess(),
            class_names=self.class_names[:],
        )
        dlg.exec()

    def open_low_quality_cleanup_dialog(self) -> None:
        dlg = LowQualityCleanupDialog(
            self,
            project_dir=self._get_current_project_dir_for_preprocess(),
        )
        dlg.exec()
        self._refresh_after_preprocess_if_needed()

    def open_prelabel_review_dialog(self) -> None:
        dlg = PrelabelReviewDialog(
            self,
            project_dir=self._get_current_project_dir_for_preprocess(),
        )
        dlg.exec()
        self._refresh_after_preprocess_if_needed()

    def open_model_version_dialog(self) -> None:
        dlg = ModelVersionDialog(
            self,
            project_data=self.project_manager.current_project or {},
            project_manager=self.project_manager,
            refresh_callback=lambda: self.show_project_info(self.project_manager.current_project or {}),
        )
        dlg.exec()

    def open_project_package_dialog(self) -> None:
        dlg = ProjectPackageDialog(
            self,
            project_dir=self._get_current_project_dir_for_preprocess(),
        )
        dlg.exec()

    def _refresh_after_preprocess_if_needed(self) -> None:
        """数据处理后刷新当前项目图片列表、状态缓存和项目信息。"""
        if self.dataset_manager is None:
            return

        try:
            self.rebuild_image_status_index()
        except Exception:
            pass

        try:
            self.refresh_image_list()
        except Exception:
            pass

        try:
            self.show_project_info(self.project_manager.current_project or {})
        except Exception:
            pass

    def _init_shortcuts(self) -> None:
        self.prev_image_action.setShortcut("A")
        self.next_image_action.setShortcut("D")
        self.delete_selected_action.setShortcut("Delete")
        self.toggle_mode_action.setShortcut("Space")
        self.save_current_action.setShortcut("Ctrl+S")

        self.prev_image_action.setShortcutContext(Qt.ApplicationShortcut)
        self.next_image_action.setShortcutContext(Qt.ApplicationShortcut)
        self.delete_selected_action.setShortcutContext(Qt.ApplicationShortcut)
        self.toggle_mode_action.setShortcutContext(Qt.ApplicationShortcut)
        self.save_current_action.setShortcutContext(Qt.ApplicationShortcut)

        self.confirm_auto_shortcut = QShortcut(QKeySequence(Qt.Key_Return), self)
        self.confirm_auto_shortcut.setContext(Qt.ApplicationShortcut)
        self.confirm_auto_shortcut.activated.connect(self.confirm_current_image_auto_boxes)

        self.confirm_auto_shortcut_enter = QShortcut(QKeySequence(Qt.Key_Enter), self)
        self.confirm_auto_shortcut_enter.setContext(Qt.ApplicationShortcut)
        self.confirm_auto_shortcut_enter.activated.connect(self.confirm_current_image_auto_boxes)

        self.copy_prev_shortcut = QShortcut(QKeySequence("Ctrl+Shift+V"), self)
        self.copy_prev_shortcut.setContext(Qt.ApplicationShortcut)
        self.copy_prev_shortcut.activated.connect(self.copy_previous_image_annotations)

        self.delete_auto_shortcut = QShortcut(QKeySequence("Ctrl+Delete"), self)
        self.delete_auto_shortcut.setContext(Qt.ApplicationShortcut)
        self.delete_auto_shortcut.activated.connect(self.delete_current_image_all_auto_boxes)

        self.undo_shortcut = QShortcut(QKeySequence("Ctrl+Z"), self)
        self.undo_shortcut.setContext(Qt.ApplicationShortcut)
        self.undo_shortcut.activated.connect(self.undo_current_image_annotations)

        self.redo_shortcut = QShortcut(QKeySequence("Ctrl+Y"), self)
        self.redo_shortcut.setContext(Qt.ApplicationShortcut)
        self.redo_shortcut.activated.connect(self.redo_current_image_annotations)

        self.export_model_shortcut = QShortcut(QKeySequence("Ctrl+E"), self)
        self.export_model_shortcut.setContext(Qt.ApplicationShortcut)
        self.export_model_shortcut.activated.connect(self.export_model_dialog)

        self.number_shortcuts: list[QShortcut] = []

        for i in range(10):
            shortcut_main = QShortcut(QKeySequence(str(i)), self)
            shortcut_main.setContext(Qt.ApplicationShortcut)
            shortcut_main.activated.connect(lambda idx=i: self.select_class_by_index(idx))
            self.number_shortcuts.append(shortcut_main)

            shortcut_numpad = QShortcut(QKeySequence(f"Num+{i}"), self)
            shortcut_numpad.setContext(Qt.ApplicationShortcut)
            shortcut_numpad.activated.connect(lambda idx=i: self.select_class_by_index(idx))
            self.number_shortcuts.append(shortcut_numpad)

    def _connect_signals(self) -> None:
        self.canvas_widget.annotations_changed.connect(self.on_canvas_annotations_changed)
        self.canvas_widget.mouse_position_changed.connect(self.on_canvas_mouse_position_changed)
        self.canvas_widget.label_double_clicked.connect(self.on_canvas_label_double_clicked)

    def _collect_image_files_from_folder(self, folder_path: str) -> list[str]:
        folder = Path(folder_path)
        if not folder.exists():
            return []

        suffixes = DatasetManager.SUPPORTED_IMAGE_SUFFIXES
        file_paths: list[str] = []

        for path in folder.rglob("*"):
            if path.is_file() and path.suffix.lower() in suffixes:
                file_paths.append(str(path))

        file_paths.sort()
        return file_paths

    def _save_window_layout(self) -> None:
        self.settings.setValue("main_window/geometry", self.saveGeometry())
        self.settings.setValue("main_window/state", self.saveState())
        self.settings.setValue("main_window/main_splitter", self.main_splitter.saveState())
        self.settings.setValue("main_window/left_splitter", self.left_splitter.saveState())

    def _restore_window_layout(self) -> None:
        geometry = self.settings.value("main_window/geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)

        state = self.settings.value("main_window/state")
        if state is not None:
            self.restoreState(state)

        main_splitter_state = self.settings.value("main_window/main_splitter")
        if main_splitter_state is not None:
            self.main_splitter.restoreState(main_splitter_state)

        left_splitter_state = self.settings.value("main_window/left_splitter")
        if left_splitter_state is not None:
            self.left_splitter.restoreState(left_splitter_state)

    def rebuild_image_status_index(self) -> None:
        self.image_status_index = {}

        if self.dataset_manager is None:
            return

        for image_name in self.dataset_manager.list_images():
            self.image_status_index[image_name] = self.dataset_manager.get_image_annotation_status(image_name)

    def update_image_status_index_for_one(self, image_name: str) -> None:
        if self.dataset_manager is None:
            return

        self.image_status_index[image_name] = self.dataset_manager.get_image_annotation_status(image_name)

    def update_image_status_index_for_many(self, image_names: list[str]) -> None:
        if self.dataset_manager is None:
            return

        for image_name in image_names:
            self.image_status_index[image_name] = self.dataset_manager.get_image_annotation_status(image_name)

    def get_cached_image_status(self, image_name: str) -> str:
        status = self.image_status_index.get(image_name)
        if status:
            return status

        if self.dataset_manager is None:
            return "unlabeled"

        status = self.dataset_manager.get_image_annotation_status(image_name)
        self.image_status_index[image_name] = status
        return status

    def refresh_environment_status(self) -> None:
        """后台刷新环境状态，避免启动或点击刷新时阻塞主界面。"""
        if self.env_status_thread is not None and self.env_status_thread.isRunning():
            self.env_status_label.setText("环境：检测中...")
            return

        self.env_status_label.setText("环境：检测中...")
        self.env_status_label.setToolTip("正在后台检测 Python / Torch / CUDA / NVIDIA 环境...")

        self.env_status_thread = QThread(self)
        self.env_status_worker = EnvironmentStatusWorker(self.env_manager)
        self.env_status_worker.moveToThread(self.env_status_thread)

        self.env_status_thread.started.connect(self.env_status_worker.run)
        self.env_status_worker.finished.connect(self.on_environment_status_finished)
        self.env_status_worker.error.connect(self.on_environment_status_error)
        self.env_status_worker.finished.connect(self.env_status_thread.quit)
        self.env_status_worker.finished.connect(self.env_status_worker.deleteLater)
        self.env_status_thread.finished.connect(self.env_status_thread.deleteLater)
        self.env_status_thread.finished.connect(self._clear_environment_status_worker_refs)

        self.env_status_thread.start()

    def _clear_environment_status_worker_refs(self) -> None:
        self.env_status_thread = None
        self.env_status_worker = None

    def on_environment_status_finished(self, env_info: dict) -> None:
        torch_info = env_info.get("torch", {}) or {}
        nvidia_info = env_info.get("nvidia", {}) or {}

        short_text = (
            "环境："
            f"Py {env_info.get('python_version', '-')}"
            f" | Torch {'已安装' if torch_info.get('installed') else '未安装'}"
            f" | device={env_info.get('recommended_device', 'cpu')}"
            f" | target={env_info.get('recommended_install_target', 'cpu')}"
        )
        self.env_status_label.setText(short_text)

        full_parts = [
            f"Python {env_info.get('python_version', '-')}",
            f"Python路径: {env_info.get('python_executable', '-')}",
            f"Torch: {torch_info.get('version') if torch_info.get('installed') else '未安装'}",
            f"CUDA可用: {'是' if torch_info.get('cuda_available') else '否'}",
            f"GPU数: {torch_info.get('cuda_device_count', 0)}",
            f"推荐device: {env_info.get('recommended_device', 'cpu')}",
            f"推荐训练环境: {env_info.get('recommended_install_target', 'cpu')}",
            f"训练支持: {env_info.get('supported_family', 'YOLOv8 / YOLOv5u / YOLO11')}",
        ]
        if nvidia_info.get("available"):
            full_parts.append(f"显卡: {nvidia_info.get('gpu_name')}")
            full_parts.append(f"驱动: {nvidia_info.get('driver_version')}")
        else:
            full_parts.append("显卡: 未检测到 NVIDIA")
        reason = env_info.get("recommended_install_reason", "")
        if reason:
            full_parts.append(f"推荐依据: {reason}")

        self.env_status_label.setToolTip(" | ".join(full_parts))

    def on_environment_status_error(self, message: str) -> None:
        self.env_status_label.setText("环境：获取失败")
        self.env_status_label.setToolTip(str(message))

    def install_or_repair_environment(self) -> None:
        try:
            env_info = self.env_manager.get_environment_status()
            torch_info = env_info.get("torch", {})
            nvidia_info = env_info.get("nvidia", {})
            supported_family = env_info.get("supported_family", "YOLOv8 / YOLOv5u / YOLO11")

            message = (
                "将使用当前 Python 环境自动安装 / 修复 Ultralytics 训练依赖。\n\n"
                "支持训练体系: {}\n"
                "Python: {}\n"
                "PyTorch 已安装: {}\n"
                "检测到 NVIDIA GPU: {}\n"
                "当前可用训练设备: {}\n"
                "推荐安装目标: {}\n\n"
                "点击“确定”后会打开安装窗口并实时显示进度。"
            ).format(
                supported_family,
                env_info.get("python_executable", ""),
                "是" if torch_info.get("installed") else "否",
                "是" if nvidia_info.get("available") else "否",
                env_info.get("recommended_device", "cpu"),
                env_info.get("recommended_install_target", "cpu"),
            )

            reply = QMessageBox.question(
                self,
                "一键安装/修复 Ultralytics 环境",
                message,
                QMessageBox.Ok | QMessageBox.Cancel,
            )
            if reply != QMessageBox.Ok:
                return

            dialog = InstallDialog(self.env_manager, self, mode="auto")
            dialog.exec()
            self.refresh_environment_status()
        except Exception as e:
            QMessageBox.critical(self, "启动安装失败", str(e))

    def ensure_project_defaults(self, project_data: dict[str, Any]) -> None:
        changed = False

        if "labels_meta_dir" not in project_data:
            project_data["labels_meta_dir"] = "labels_meta"
            changed = True

        train_cfg = project_data.get("train_config") or {}
        default_train_cfg = {
            "train_backend": "ultralytics",
            "supported_family": "YOLOv8 / YOLOv5u / YOLO11",
            "train_mode": "finetune",
            "model": "yolov8n.pt",
            "custom_model_path": "",
            "resume_checkpoint": "",
            "epochs": 100,
            "imgsz": 640,
            "batch": 16,
            "device": "auto",
            "val_ratio": 0.2,
            "split_seed": 42,
            "dataset_dir_name": "yolo_dataset",
            "run_name": "exp",
        }
        merged_train_cfg = {**default_train_cfg, **train_cfg}
        if merged_train_cfg != train_cfg:
            project_data["train_config"] = merged_train_cfg
            changed = True

        training_state = project_data.get("training_state") or {}
        default_training_state = {
            "auto_use_current_best": True,
            "current_best_version": "",
            "current_best_model": "",
            "current_best_model_versioned": "",
            "last_checkpoint": "",
        }
        merged_training_state = {**default_training_state, **training_state}
        if merged_training_state != training_state:
            project_data["training_state"] = merged_training_state
            changed = True

        prelabel_config = project_data.get("prelabel_config") or {}
        default_prelabel_config = {
            "last_model_path": "",
            "backend_type": "ultralytics",
            "conf": 0.25,
            "iou": 0.45,
            "skip_existing": True,
        }
        merged_prelabel_config = {**default_prelabel_config, **prelabel_config}
        if merged_prelabel_config != prelabel_config:
            project_data["prelabel_config"] = merged_prelabel_config
            changed = True

        import_dataset_config = project_data.get("import_dataset_config") or {}
        default_import_dataset_config = {
            "dataset_root": "",
            "import_train": True,
            "import_val": True,
            "overwrite_class_names": False,
        }
        merged_import_dataset_config = {**default_import_dataset_config, **import_dataset_config}
        if merged_import_dataset_config != import_dataset_config:
            project_data["import_dataset_config"] = merged_import_dataset_config
            changed = True

        export_config = project_data.get("export_config") or {}
        default_export_config = {
            "export_target": "ultralytics_only",
            "dataset_dir_name": "yolo_dataset",
            "val_ratio": 0.2,
            "split_seed": 42,
            "generate_train_script": True,
            "train_script_type": "ultralytics",
            "train_model": "yolov8n.pt",
            "train_epochs": 100,
            "train_imgsz": 640,
            "train_batch": 16,
            "train_device": "auto",
            "train_workers": 8,
            "train_project": "runs/train",
            "train_name": "exp",
            "generate_ultralytics_script": True,
            "ultra_model": "yolov8n.pt",
            "ultra_epochs": 100,
            "ultra_imgsz": 640,
            "ultra_batch": 16,
            "ultra_device": "auto",
            "ultra_workers": 8,
            "ultra_project": "runs/train",
            "ultra_name": "exp",
            "generate_legacy_script": True,
            "generate_yolov5_bat": True,
            "yolov5_root": "",
            "legacy_export_base_dir": "",
            "legacy_export_dir": "",
            "legacy_weights": "yolov5s.pt",
            "legacy_epochs": 100,
            "legacy_imgsz": 640,
            "legacy_batch": 16,
            "legacy_device": "0",
            "legacy_workers": 8,
            "legacy_project": "runs/train",
            "legacy_name": "exp",
        }
        merged_export_config = {**default_export_config, **export_config}
        if merged_export_config != export_config:
            project_data["export_config"] = merged_export_config
            changed = True

        project_root = Path(project_data["project_root"])
        (project_root / project_data.get("labels_meta_dir", "labels_meta")).mkdir(parents=True, exist_ok=True)
        (project_root / project_data.get("models_dir", "models")).mkdir(parents=True, exist_ok=True)
        (project_root / project_data.get("runs_dir", "runs")).mkdir(parents=True, exist_ok=True)

        self.project_manager.current_project = project_data
        if changed:
            self.project_manager.save_current_project()

    def create_new_project(self) -> None:
        base_dir = QFileDialog.getExistingDirectory(self, "选择项目保存位置")
        if not base_dir:
            return

        project_name, ok = QInputDialog.getText(self, "新建项目", "请输入项目名称：")
        if not ok or not project_name.strip():
            return

        class_text, ok = QInputDialog.getText(
            self,
            "类别设置",
            "请输入类别名称，多个类别用英文逗号分隔：\n例如：ok,ng",
        )
        if not ok or not class_text.strip():
            return

        class_names = [x.strip() for x in class_text.split(",") if x.strip()]

        try:
            project_data = self.project_manager.create_project(
                base_dir=base_dir,
                project_name=project_name.strip(),
                class_names=class_names,
            )
            self.ensure_project_defaults(project_data)
            current_project = self.project_manager.current_project or project_data
            self.dataset_manager = DatasetManager(current_project)
            self.train_manager = TrainManager(current_project)
            self.rebuild_image_status_index()
            self.show_project_info(current_project)
            self.refresh_class_list(current_project.get("class_names", []))
            self.refresh_image_list()
            self.clear_canvas()
            QMessageBox.information(self, "成功", "项目创建成功")
        except Exception as e:
            QMessageBox.critical(self, "错误", str(e))

    def open_project(self) -> None:
        project_yaml_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 project.yaml",
            "",
            "YAML Files (*.yaml *.yml)",
        )
        if not project_yaml_path:
            return

        try:
            project_data = self.project_manager.load_project(project_yaml_path)
            self.ensure_project_defaults(project_data)
            current_project = self.project_manager.current_project or project_data
            self.dataset_manager = DatasetManager(current_project)
            self.train_manager = TrainManager(current_project)
            self.rebuild_image_status_index()
            self.show_project_info(current_project)
            self.refresh_class_list(current_project.get("class_names", []))
            self.refresh_image_list()
            self.clear_canvas()
            QMessageBox.information(self, "成功", "项目加载成功")
        except Exception as e:
            QMessageBox.critical(self, "错误", str(e))

    def import_images(self) -> None:
        if self.project_manager.current_project is None or self.dataset_manager is None:
            QMessageBox.warning(self, "提示", "请先新建或打开一个项目")
            return

        file_paths, _ = QFileDialog.getOpenFileNames(
            self,
            "选择图片",
            "",
            "Images (*.jpg *.jpeg *.png *.bmp *.webp)",
        )
        if not file_paths:
            return

        try:
            imported_names = self.dataset_manager.import_images(file_paths)
            self.update_image_status_index_for_many(imported_names)
            self.refresh_image_list()
            self.show_project_info(self.project_manager.current_project or {})

            if imported_names:
                QMessageBox.information(self, "成功", f"成功导入 {len(imported_names)} 张图片")
            else:
                QMessageBox.warning(self, "提示", "没有成功导入任何图片，请检查图片格式")
        except Exception as e:
            QMessageBox.critical(self, "错误", str(e))

    def import_image_folder(self) -> None:
        if self.project_manager.current_project is None or self.dataset_manager is None:
            QMessageBox.warning(self, "提示", "请先新建或打开一个项目")
            return

        folder_path = QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        if not folder_path:
            return

        try:
            file_paths = self._collect_image_files_from_folder(folder_path)
            if not file_paths:
                QMessageBox.warning(self, "提示", "所选文件夹中没有找到支持的图片文件")
                return

            imported_names = self.dataset_manager.import_images(file_paths)
            self.update_image_status_index_for_many(imported_names)
            self.refresh_image_list()
            self.show_project_info(self.project_manager.current_project or {})

            QMessageBox.information(
                self,
                "导入完成",
                f"扫描到 {len(file_paths)} 张图片，成功导入 {len(imported_names)} 张图片",
            )
        except Exception as e:
            QMessageBox.critical(self, "错误", str(e))

    def import_existing_yolo_dataset(self) -> None:
        if self.project_manager.current_project is None or self.dataset_manager is None:
            QMessageBox.warning(self, "提示", "请先新建或打开一个项目")
            return

        if self.import_dataset_thread is not None and self.import_dataset_thread.isRunning():
            QMessageBox.information(self, "提示", "当前已有导入任务在运行")
            return

        project_data = self.project_manager.current_project
        import_cfg = project_data.get("import_dataset_config", {}) or {}

        dialog = ImportYoloDatasetDialog(
            default_dataset_root=str(import_cfg.get("dataset_root", "")),
            default_import_train=bool(import_cfg.get("import_train", True)),
            default_import_val=bool(import_cfg.get("import_val", True)),
            default_overwrite_class_names=bool(import_cfg.get("overwrite_class_names", False)),
            parent=self,
        )
        if dialog.exec() != QDialog.Accepted:
            return

        options = dialog.get_options()

        try:
            inspect_result = self.dataset_manager.inspect_yolo_dataset(str(options["dataset_root"]))
            dialog.set_inspect_result(inspect_result)

            current_classes = project_data.get("class_names", []) or []
            imported_class_names = inspect_result.get("class_names", []) or []

            if bool(options["overwrite_class_names"]) and current_classes:
                reply = QMessageBox.question(
                    self,
                    "确认覆盖类别",
                    "当前项目已经存在类别定义。\n"
                    "如果继续，当前项目类别将被外部 dataset.yaml 中的类别覆盖。\n\n"
                    f"当前项目类别: {', '.join(current_classes) if current_classes else '(空)'}\n"
                    f"外部数据集类别: {', '.join(imported_class_names) if imported_class_names else '(未检测到)'}\n\n"
                    "是否继续？",
                    QMessageBox.Yes | QMessageBox.No,
                )
                if reply != QMessageBox.Yes:
                    return

            self.pending_import_options = dict(options)
            self.pending_import_inspect_result = dict(inspect_result)

            log_dialog = self._ensure_import_dataset_log_dialog()
            log_dialog.clear_log()
            log_dialog.set_summary(self._build_import_dataset_summary_text(options, inspect_result))
            log_dialog.mark_running()
            log_dialog.show()
            log_dialog.raise_()
            log_dialog.activateWindow()

            self.import_dataset_thread = QThread(self)
            self.import_dataset_worker = ImportYoloDatasetWorker(
                dataset_manager=self.dataset_manager,
                dataset_root=str(options["dataset_root"]),
                import_train=bool(options["import_train"]),
                import_val=bool(options["import_val"]),
                overwrite_class_names=bool(options["overwrite_class_names"]),
            )
            self.import_dataset_worker.moveToThread(self.import_dataset_thread)

            self.import_dataset_thread.started.connect(self.import_dataset_worker.run)
            self.import_dataset_worker.progress.connect(self.on_import_dataset_progress)
            self.import_dataset_worker.log.connect(self.on_import_dataset_log)
            self.import_dataset_worker.error.connect(self.on_import_dataset_error)
            self.import_dataset_worker.finished.connect(self.on_import_dataset_finished)

            self.import_dataset_worker.finished.connect(self.import_dataset_thread.quit)
            self.import_dataset_worker.finished.connect(self.import_dataset_worker.deleteLater)
            self.import_dataset_thread.finished.connect(self.import_dataset_thread.deleteLater)

            self.import_existing_yolo_dataset_action.setEnabled(False)
            self.import_dataset_thread.start()

        except Exception as e:
            QMessageBox.critical(self, "导入失败", str(e))

    def _handle_import_dataset_inspect_request(self, dialog: ImportYoloDatasetDialog) -> None:
        if self.dataset_manager is None:
            QMessageBox.warning(self, "提示", "当前项目未加载")
            return

        dataset_root = dialog.dataset_root_edit.text().strip()
        if not dataset_root:
            QMessageBox.warning(self, "提示", "请先选择外部 YOLO 数据集根目录")
            return

        try:
            result = self.dataset_manager.inspect_yolo_dataset(dataset_root)
            dialog.set_inspect_result(result)
            QMessageBox.information(self, "检测完成", "数据集结构检测完成，请查看“结构检测结果”区域。")
        except Exception as e:
            dialog.set_inspect_result(None)
            QMessageBox.critical(self, "检测失败", str(e))

    def refresh_class_list(self, class_names: list[str]) -> None:
        self.class_names = class_names or []
        self.class_list_widget.clear()

        for idx, class_name in enumerate(self.class_names):
            item = QListWidgetItem(f"[{idx}] {class_name}")
            self.class_list_widget.addItem(item)

        self.canvas_widget.set_class_names(self.class_names)

        if self.class_names:
            self.class_list_widget.setCurrentRow(0)
            self.canvas_widget.set_current_class_id(0)
            self.current_class_label.setText(f"当前类别：{self.class_names[0]} (id=0)")
        else:
            self.current_class_label.setText("当前类别：未选择")

    def select_class_by_index(self, idx: int) -> None:
        if idx < 0 or idx >= len(self.class_names):
            return

        self.class_list_widget.setCurrentRow(idx)
        self.canvas_widget.set_current_class_id(idx)
        self.current_class_label.setText(f"当前类别：{self.class_names[idx]} (id={idx})")

    def on_class_item_clicked(self, item: QListWidgetItem) -> None:
        row = self.class_list_widget.row(item)
        if row < 0 or row >= len(self.class_names):
            return

        self.canvas_widget.set_current_class_id(row)
        self.current_class_label.setText(f"当前类别：{self.class_names[row]} (id={row})")

    def on_canvas_label_double_clicked(self, box_index: int) -> None:
        if self.current_image_path is None or self.dataset_manager is None:
            return

        boxes = self.canvas_widget.get_current_annotations()
        if not (0 <= box_index < len(boxes)):
            return

        current_class_id = int(boxes[box_index].get("class_id", 0))
        current_label = self.class_names[current_class_id] if 0 <= current_class_id < len(self.class_names) else ""

        label_text, ok = QInputDialog.getItem(
            self,
            "修改标签",
            "请选择已有标签，或直接输入新标签：",
            self.class_names,
            current_class_id if 0 <= current_class_id < len(self.class_names) else 0,
            True,
        )
        if not ok:
            return

        label_text = label_text.strip()
        if not label_text:
            return

        if label_text in self.class_names:
            new_class_id = self.class_names.index(label_text)
        else:
            reply = QMessageBox.question(
                self,
                "新增标签",
                f"标签“{label_text}”不存在，是否新增并使用该标签？",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

            self.class_names.append(label_text)

            if self.project_manager.current_project is not None:
                self.project_manager.current_project["class_names"] = self.class_names[:]
                try:
                    self.project_manager.save_current_project()
                except Exception as e:
                    QMessageBox.critical(self, "保存标签失败", str(e))
                    self.class_names.pop()
                    return

            self.refresh_class_list(self.class_names)
            new_class_id = len(self.class_names) - 1

        if new_class_id == current_class_id and label_text == current_label:
            return

        self.canvas_widget.set_box_class_id(box_index, new_class_id)
        self.show_project_info(self.project_manager.current_project or {})
        self.save_current_annotations(silent=True)

    def refresh_image_list(self) -> None:
        current_name = None
        current_item = self.image_list_widget.currentItem()
        if current_item is not None:
            current_name = current_item.data(Qt.UserRole)

        self.image_list_widget.clear()

        if self.dataset_manager is None:
            self.image_count_label.setText("共 0 张图片")
            return

        image_names = self.dataset_manager.list_images()
        filter_mode = self.image_filter_combo.currentData() if hasattr(self, "image_filter_combo") else self.IMAGE_FILTER_ALL

        visible_count = 0
        total_count = len(image_names)

        for image_name in image_names:
            status = self.get_cached_image_status(image_name)

            if filter_mode == self.IMAGE_FILTER_UNLABELED and status != "unlabeled":
                continue
            if filter_mode == self.IMAGE_FILTER_PRELABELED and status != "prelabeled":
                continue
            if filter_mode == self.IMAGE_FILTER_COMPLETED and status != "completed":
                continue

            if status == "unlabeled":
                prefix = "○"
            elif status == "prelabeled":
                prefix = "A"
            else:
                prefix = "✓"

            item = QListWidgetItem(f"{prefix} {image_name}")
            item.setData(Qt.UserRole, image_name)
            item.setData(Qt.UserRole + 1, status)
            self.image_list_widget.addItem(item)
            visible_count += 1

        if filter_mode == self.IMAGE_FILTER_ALL:
            self.image_count_label.setText(f"共 {total_count} 张图片")
        else:
            self.image_count_label.setText(f"显示 {visible_count} / 总计 {total_count} 张")

        if current_name is not None:
            for i in range(self.image_list_widget.count()):
                item = self.image_list_widget.item(i)
                if item.data(Qt.UserRole) == current_name:
                    self.image_list_widget.setCurrentItem(item)
                    break

    def update_current_image_item_status(self) -> None:
        if self.dataset_manager is None or self.current_image_path is None:
            return

        target_name = self.current_image_path.name
        status = self.get_cached_image_status(target_name)

        if status == "unlabeled":
            prefix = "○"
        elif status == "prelabeled":
            prefix = "A"
        else:
            prefix = "✓"

        found = False
        current_filter = self.image_filter_combo.currentData() if hasattr(self, "image_filter_combo") else self.IMAGE_FILTER_ALL

        for i in range(self.image_list_widget.count()):
            item = self.image_list_widget.item(i)
            if item.data(Qt.UserRole) == target_name:
                found = True

                should_hide = (
                    (current_filter == self.IMAGE_FILTER_UNLABELED and status != "unlabeled")
                    or (current_filter == self.IMAGE_FILTER_PRELABELED and status != "prelabeled")
                    or (current_filter == self.IMAGE_FILTER_COMPLETED and status != "completed")
                )
                if should_hide:
                    self.refresh_image_list()
                    return

                item.setText(f"{prefix} {target_name}")
                item.setData(Qt.UserRole + 1, status)
                break

        if not found:
            self.refresh_image_list()

    def on_image_item_clicked(self, item: QListWidgetItem) -> None:
        if self.dataset_manager is None:
            return

        image_name = item.data(Qt.UserRole)
        image_path = self.dataset_manager.get_image_path(image_name)
        self.show_image(image_path)

    def show_image(self, image_path: Path) -> None:
        if not image_path.exists():
            QMessageBox.warning(self, "提示", f"图片不存在: {image_path}")
            return

        self.current_image_path = image_path
        self.image_name_label.setText(f"当前图片：{image_path.name}")

        self.canvas_widget.load_image(image_path)

        if self.dataset_manager is not None:
            boxes = self.dataset_manager.load_image_annotations(image_path.name)
            self.canvas_widget.set_current_annotations(boxes)

            image_size = self.dataset_manager.get_image_size(image_path.name)
            if image_size is not None:
                self.resolution_label.setText(f"分辨率：{image_size[0]} x {image_size[1]}")
            else:
                self.resolution_label.setText("分辨率：-")

    def save_current_annotations(self, silent: bool = False) -> None:
        if self.current_image_path is None:
            if not silent:
                QMessageBox.information(self, "提示", "请先选择一张图片")
            return

        if self.dataset_manager is None:
            if not silent:
                QMessageBox.warning(self, "提示", "当前项目未加载")
            return

        try:
            boxes = self.canvas_widget.get_current_annotations()
            self.dataset_manager.save_image_annotations(self.current_image_path.name, boxes)
            self.update_image_status_index_for_one(self.current_image_path.name)
            self.update_current_image_item_status()
            if not silent:
                QMessageBox.information(self, "成功", "当前图片标注已保存")
        except Exception as e:
            if not silent:
                QMessageBox.critical(self, "错误", str(e))

    def confirm_current_image_auto_boxes(self) -> None:
        if self.current_image_path is None:
            return

        changed_count = self.canvas_widget.confirm_all_auto_boxes(emit_signal=False)
        if changed_count <= 0:
            self.statusBar().showMessage("当前图片没有需要确认的 A 框", 2500)
            return

        self.save_current_annotations(silent=True)
        self.show_project_info(self.project_manager.current_project or {})
        self.statusBar().showMessage(f"已将当前图片 {changed_count} 个 A 框确认成 M", 3000)
        self.goto_next_prelabeled_image_if_possible()

    def goto_next_prelabeled_image_if_possible(self) -> None:
        if self.dataset_manager is None or self.current_image_path is None:
            return

        image_names = self.dataset_manager.list_images()
        if not image_names:
            return

        current_name = self.current_image_path.name
        try:
            start_index = image_names.index(current_name) + 1
        except ValueError:
            start_index = 0

        ordered_names = image_names[start_index:] + image_names[:start_index]
        for image_name in ordered_names:
            if image_name == current_name:
                continue
            status = self.dataset_manager.get_image_annotation_status(image_name)
            self.image_status_index[image_name] = status
            if status == "prelabeled":
                current_filter = self.image_filter_combo.currentData() if hasattr(self, "image_filter_combo") else self.IMAGE_FILTER_ALL
                if current_filter != self.IMAGE_FILTER_ALL:
                    self.refresh_image_list()
                for i in range(self.image_list_widget.count()):
                    item = self.image_list_widget.item(i)
                    if item.data(Qt.UserRole) == image_name:
                        self.image_list_widget.setCurrentItem(item)
                        self.on_image_item_clicked(item)
                        return
                return

        self.refresh_image_list()

    def confirm_all_prelabeled_images(self) -> None:
        """
        一键全部审核：后台批量将 labels_meta 中的 auto 框确认为 manual。

        注意：
        1. 只修改 labels_meta/*.json 的 source/confidence；
        2. 不重新读取图片尺寸；
        3. 不重写 YOLO txt 坐标；
        4. 完成后统一刷新图片列表、项目信息和当前画布。
        """
        if self.project_manager.current_project is None or self.dataset_manager is None:
            QMessageBox.warning(self, "提示", "请先新建或打开一个项目")
            return

        if self.batch_review_thread is not None and self.batch_review_thread.isRunning():
            QMessageBox.information(self, "提示", "当前已有一键全部审核任务正在运行")
            return

        image_names = self.dataset_manager.list_images()
        if not image_names:
            QMessageBox.information(self, "提示", "当前项目没有图片，无需审核")
            return

        prelabel_count = 0
        for image_name in image_names:
            status = self.get_cached_image_status(image_name)
            if status == "prelabeled":
                prelabel_count += 1

        if prelabel_count <= 0:
            QMessageBox.information(self, "提示", "当前项目没有已预标注图片，无需审核")
            return

        reply = QMessageBox.question(
            self,
            "一键全部审核",
            "确定要将当前项目中所有预标注 A 框一键审核确认成 M 框吗？\n\n"
            f"当前检测到已预标注图片：{prelabel_count} 张。\n\n"
            "说明：该操作只修改 labels_meta 中的 source 状态，不修改框坐标，速度更快且不会卡住界面。",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        project_data = self.project_manager.current_project
        project_root = Path(project_data["project_root"])
        labels_meta_dir = project_root / project_data.get("labels_meta_dir", "labels_meta")

        if not labels_meta_dir.exists():
            QMessageBox.information(self, "提示", "当前项目没有 labels_meta 目录，无需审核")
            return

        self.confirm_all_review_top_btn.setEnabled(False)
        self.confirm_all_auto_btn.setEnabled(False)
        self.statusBar().showMessage("一键全部审核启动中...")
        self.info_label.setText("一键全部审核中：正在启动后台任务...")

        self.batch_review_thread = QThread(self)
        self.batch_review_worker = BatchReviewWorker(
            image_names=image_names,
            labels_meta_dir=str(labels_meta_dir),
        )
        self.batch_review_worker.moveToThread(self.batch_review_thread)

        self.batch_review_thread.started.connect(self.batch_review_worker.run)
        self.batch_review_worker.progress.connect(self.on_batch_review_progress)
        self.batch_review_worker.log.connect(self.on_batch_review_log)
        self.batch_review_worker.error.connect(self.on_batch_review_error)
        self.batch_review_worker.finished.connect(self.on_batch_review_finished)

        self.batch_review_worker.finished.connect(self.batch_review_thread.quit)
        self.batch_review_worker.finished.connect(self.batch_review_worker.deleteLater)
        self.batch_review_thread.finished.connect(self.batch_review_thread.deleteLater)

        self.batch_review_thread.start()

    def on_batch_review_progress(self, current: int, total: int, image_name: str) -> None:
        text = f"一键全部审核中：{current}/{total} - {image_name}"
        self.info_label.setText(text)
        self.statusBar().showMessage(text, 3000)

    def on_batch_review_log(self, text: str) -> None:
        text = str(text or "").strip()
        if not text:
            return
        print(text)
        self.statusBar().showMessage(text, 3000)

    def on_batch_review_error(self, text: str) -> None:
        text = str(text or "").strip()
        if text:
            print(f"[BATCH_REVIEW_ERROR] {text}")

    def on_batch_review_finished(self, result: dict) -> None:
        self.confirm_all_review_top_btn.setEnabled(True)
        self.confirm_all_auto_btn.setEnabled(True)

        ok = bool(result.get("ok", False))
        cancelled = bool(result.get("cancelled", False))
        total = int(result.get("total", 0))
        reviewed_image_count = int(result.get("reviewed_image_count", 0))
        reviewed_box_count = int(result.get("reviewed_box_count", 0))
        changed_names = list(result.get("changed_names", []) or [])
        error_count = int(result.get("error_count", 0))
        message = str(result.get("message", ""))

        self.batch_review_thread = None
        self.batch_review_worker = None

        if self.dataset_manager is not None:
            if changed_names:
                self.update_image_status_index_for_many([str(x) for x in changed_names])
            else:
                self.rebuild_image_status_index()

            self.refresh_image_list()

            if self.current_image_path is not None:
                boxes = self.dataset_manager.load_image_annotations(self.current_image_path.name)
                self.canvas_widget.set_current_annotations(boxes)

        self.show_project_info(self.project_manager.current_project or {})

        if ok:
            self.info_label.setText(f"当前项目：{(self.project_manager.current_project or {}).get('project_name', '')}")
            self.statusBar().showMessage(
                f"一键全部审核完成：审核 {reviewed_image_count} 张图片，确认 {reviewed_box_count} 个框",
                5000,
            )
            QMessageBox.information(
                self,
                "一键全部审核完成",
                "一键全部审核完成。\n\n"
                f"扫描图片数：{total}\n"
                f"审核图片数：{reviewed_image_count}\n"
                f"确认框数：{reviewed_box_count}\n"
                f"错误数量：{error_count}",
            )
        elif cancelled:
            self.statusBar().showMessage("一键全部审核已取消", 5000)
            QMessageBox.information(self, "一键全部审核取消", message or "一键全部审核已取消")
        else:
            self.statusBar().showMessage("一键全部审核失败", 5000)
            QMessageBox.warning(self, "一键全部审核失败", message or "未知错误")

    def copy_previous_image_annotations(self) -> None:
        if self.dataset_manager is None or self.current_image_path is None:
            return

        current_row = self.image_list_widget.currentRow()
        if current_row <= 0:
            QMessageBox.information(self, "提示", "当前图片前面没有可复制的上一张图片")
            return

        prev_item = self.image_list_widget.item(current_row - 1)
        if prev_item is None:
            return

        prev_image_name = prev_item.data(Qt.UserRole)
        if not prev_image_name:
            return

        prev_boxes = self.dataset_manager.load_image_annotations(prev_image_name)
        if not prev_boxes:
            QMessageBox.information(self, "提示", "上一张图片没有可复制的标注")
            return

        self.canvas_widget.copy_annotations_as_manual(prev_boxes)
        self.save_current_annotations(silent=True)
        QMessageBox.information(self, "成功", f"已复制上一张图片的 {len(prev_boxes)} 个标注框")

    def delete_current_image_all_auto_boxes(self) -> None:
        if self.current_image_path is None:
            return

        deleted_count = self.canvas_widget.delete_all_auto_boxes(emit_signal=False)
        if deleted_count <= 0:
            QMessageBox.information(self, "提示", "当前图片没有 auto 框")
            return

        self.save_current_annotations(silent=True)
        QMessageBox.information(self, "成功", f"已删除当前图片 {deleted_count} 个 auto 框")

    def undo_current_image_annotations(self) -> None:
        if self.current_image_path is None:
            return
        if self.canvas_widget.undo():
            self.save_current_annotations(silent=True)

    def redo_current_image_annotations(self) -> None:
        if self.current_image_path is None:
            return
        if self.canvas_widget.redo():
            self.save_current_annotations(silent=True)

    def on_canvas_annotations_changed(self) -> None:
        if self.auto_save_enabled:
            self.save_current_annotations(silent=True)

    def on_canvas_mouse_position_changed(self, x: int, y: int, inside: bool) -> None:
        if inside:
            self.mouse_pos_label.setText(f"鼠标位置：({x}, {y})")
        else:
            self.mouse_pos_label.setText("鼠标位置：(-, -)")

    def remove_last_annotation(self) -> None:
        if self.current_image_path is None:
            QMessageBox.information(self, "提示", "请先选择一张图片")
            return
        self.canvas_widget.remove_last_annotation()

    def delete_selected_annotation(self) -> None:
        if self.current_image_path is None:
            QMessageBox.information(self, "提示", "请先选择一张图片")
            return
        self.canvas_widget.delete_selected_annotation()

    def toggle_canvas_mode(self) -> None:
        self.canvas_widget.toggle_mode()
        self.update_mode_label()

    def update_mode_label(self) -> None:
        if self.canvas_widget.mode == "draw":
            self.mode_label.setText("模式：画框")
        else:
            self.mode_label.setText("模式：选择/编辑")

    def goto_next_image(self) -> None:
        count = self.image_list_widget.count()
        if count == 0:
            return

        current_row = self.image_list_widget.currentRow()
        target_row = 0 if current_row < 0 else min(count - 1, current_row + 1)

        item = self.image_list_widget.item(target_row)
        self.image_list_widget.setCurrentItem(item)
        self.on_image_item_clicked(item)

    def goto_prev_image(self) -> None:
        count = self.image_list_widget.count()
        if count == 0:
            return

        current_row = self.image_list_widget.currentRow()
        target_row = 0 if current_row < 0 else max(0, current_row - 1)

        item = self.image_list_widget.item(target_row)
        self.image_list_widget.setCurrentItem(item)
        self.on_image_item_clicked(item)

    def clear_canvas(self) -> None:
        self.current_image_path = None
        self.image_name_label.setText("当前未选择图片")
        self.resolution_label.setText("分辨率：-")
        self.mouse_pos_label.setText("鼠标位置：(-, -)")
        self.canvas_widget.current_image_path = None
        self.canvas_widget.original_pixmap = None
        self.canvas_widget.scaled_pixmap = None
        self.canvas_widget.image_draw_rect = None
        self.canvas_widget.selected_box_index = None
        self.canvas_widget.zoom_factor = 1.0
        self.canvas_widget.pan_offset = self.canvas_widget.pan_offset.__class__(0, 0)
        self.canvas_widget.update()

    def clear_current_annotations(self) -> None:
        if self.current_image_path is None:
            QMessageBox.information(self, "提示", "请先选择一张图片")
            return
        self.canvas_widget.clear_current_annotations()

    def _compact_path_text(self, path_text: str, keep: int = 18) -> str:
        text = str(path_text or "").strip()
        if not text:
            return "-"
        if len(text) <= keep * 2 + 3:
            return text
        return f"{text[:keep]}...{text[-keep:]}"
    
    def show_project_info(self, project_data: dict[str, Any]) -> None:
        if not project_data:
            self.info_label.setText("当前未打开任何项目")
            self.project_info_text.clear()
            return

        self.info_label.setText(f"当前项目：{project_data.get('project_name', '')}")

        total_images = 0
        unlabeled_count = 0
        prelabeled_count = 0
        completed_count = 0

        if self.dataset_manager is not None:
            image_names = self.dataset_manager.list_images()
            total_images = len(image_names)

            for image_name in image_names:
                status = self.get_cached_image_status(image_name)
                if status == "unlabeled":
                    unlabeled_count += 1
                elif status == "prelabeled":
                    prelabeled_count += 1
                elif status == "completed":
                    completed_count += 1

        project_root = str(project_data.get("project_root", "") or "")
        images_dir = str(project_data.get("images_dir", "") or "")
        labels_dir = str(project_data.get("labels_dir", "") or "")
        labels_meta_dir = str(project_data.get("labels_meta_dir", "") or "")
        models_dir = str(project_data.get("models_dir", "") or "")
        runs_dir = str(project_data.get("runs_dir", "") or "")

        train_cfg = project_data.get("train_config", {}) or {}
        training_state = project_data.get("training_state", {}) or {}
        prelabel_config = project_data.get("prelabel_config", {}) or {}

        lines: list[str] = []

        # ===== 项目核心信息 =====
        lines.extend(
            [
                f"任务类型: {project_data.get('task_type', '-')}",
                f"项目名称: {project_data.get('project_name', '-')}",
                f"项目目录: {self._compact_path_text(project_root, keep=16)}",
                "",
                f"图片目录: {images_dir}",
                f"标签目录: {labels_dir}",
                f"元数据目录: {labels_meta_dir}",
                f"模型目录: {models_dir}",
                f"训练目录: {runs_dir}",
                "",
                f"类别数: {len(project_data.get('class_names', []))}",
                f"类别: {', '.join(project_data.get('class_names', [])) if project_data.get('class_names', []) else '-'}",
                "",
                f"图片总数: {total_images}",
                f"未标注: {unlabeled_count}",
                f"已预标注: {prelabeled_count}",
                f"已人工完成: {completed_count}",
            ]
        )

        # ===== 训练配置（紧凑版）=====
        if train_cfg:
            lines.extend(
                [
                    "",
                    "[训练]",
                    f"模式: {train_cfg.get('train_mode', '-')}",
                    f"基础模型: {train_cfg.get('model', '-')}",
                    f"自定义模型: {self._compact_path_text(train_cfg.get('custom_model_path', ''), keep=14)}",
                    f"续训检查点: {self._compact_path_text(train_cfg.get('resume_checkpoint', ''), keep=14)}",
                    f"参数: epochs={train_cfg.get('epochs', '-')}, imgsz={train_cfg.get('imgsz', '-')}, batch={train_cfg.get('batch', '-')}, device={train_cfg.get('device', '-')}",
                    f"数据导出: val_ratio={train_cfg.get('val_ratio', '-')}, seed={train_cfg.get('split_seed', '-')}, dir={train_cfg.get('dataset_dir_name', '-')}",
                ]
            )

        # ===== 训练状态（紧凑版）=====
        lines.extend(
            [
                "",
                "[训练状态]",
                f"优先 current_best: {training_state.get('auto_use_current_best', True)}",
                f"best_version: {training_state.get('current_best_version', '-') or '-'}",
                f"current_best: {self._compact_path_text(training_state.get('current_best_model', ''), keep=14)}",
                f"last_checkpoint: {self._compact_path_text(training_state.get('last_checkpoint', ''), keep=14)}",
            ]
        )

        # ===== 预标注配置（只保留关键项）=====
        lines.extend(
            [
                "",
                "[预标注]",
                f"模型: {self._compact_path_text(prelabel_config.get('last_model_path', ''), keep=14)}",
                f"backend: {prelabel_config.get('backend_type', 'ultralytics')}",
                f"conf={prelabel_config.get('conf', 0.25)}, iou={prelabel_config.get('iou', 0.45)}, skip_existing={prelabel_config.get('skip_existing', True)}",
            ]
        )

        self.project_info_text.setPlainText("\n".join(lines))

    def configure_training(self) -> None:
        if self.project_manager.current_project is None:
            QMessageBox.warning(self, "提示", "请先新建或打开一个项目")
            return

        project_data = self.project_manager.current_project
        train_cfg = project_data.get("train_config", {}) or {}
        training_state = project_data.get("training_state", {}) or {}

        dialog = TrainConfigDialog(
            train_config=train_cfg,
            training_state=training_state,
            parent=self,
        )
        if dialog.exec() != QDialog.Accepted:
            return

        new_train_cfg = dialog.get_train_config()
        training_state_updates = dialog.get_training_state_updates()

        if not new_train_cfg.get("run_name"):
            QMessageBox.warning(self, "提示", "run_name 不能为空")
            return

        if not new_train_cfg.get("dataset_dir_name"):
            QMessageBox.warning(self, "提示", "dataset_dir_name 不能为空")
            return

        train_cfg.update(new_train_cfg)
        project_data["train_config"] = train_cfg

        training_state = project_data.get("training_state", {}) or {}
        training_state.update(training_state_updates)
        project_data["training_state"] = training_state

        try:
            self.project_manager.save_current_project()
            self.show_project_info(project_data)
            QMessageBox.information(self, "成功", "训练参数已保存")
        except Exception as e:
            QMessageBox.critical(self, "错误", str(e))

    def export_yolo_dataset(self) -> None:
        if self.project_manager.current_project is None or self.dataset_manager is None:
            QMessageBox.warning(self, "提示", "请先新建或打开一个项目")
            return

        try:
            project_data = self.project_manager.current_project
            train_cfg = project_data.get("train_config", {}) or {}
            export_cfg = project_data.get("export_config", {}) or {}

            dialog = ExportDatasetDialog(
                default_dataset_dir_name=str(export_cfg.get("dataset_dir_name", train_cfg.get("dataset_dir_name", "yolo_dataset"))),
                default_val_ratio=float(export_cfg.get("val_ratio", train_cfg.get("val_ratio", 0.2))),
                default_split_seed=int(export_cfg.get("split_seed", train_cfg.get("split_seed", 42))),
                default_train_model=str(export_cfg.get("ultra_model", export_cfg.get("train_model", train_cfg.get("model", "yolov8n.pt")))),
                default_epochs=int(export_cfg.get("ultra_epochs", export_cfg.get("train_epochs", train_cfg.get("epochs", 100)))),
                default_imgsz=int(export_cfg.get("ultra_imgsz", export_cfg.get("train_imgsz", train_cfg.get("imgsz", 640)))),
                default_batch=int(export_cfg.get("ultra_batch", export_cfg.get("train_batch", train_cfg.get("batch", 16)))),
                default_device=str(export_cfg.get("ultra_device", export_cfg.get("train_device", train_cfg.get("device", "auto")))),
                default_workers=int(export_cfg.get("ultra_workers", export_cfg.get("train_workers", 8))),
                default_project=str(export_cfg.get("ultra_project", export_cfg.get("train_project", "runs/train"))),
                default_name=str(export_cfg.get("ultra_name", export_cfg.get("train_name", train_cfg.get("run_name", "exp")))),
                default_train_mode=str(train_cfg.get("train_mode", "new")),
                parent=self,
            )

            export_target = str(export_cfg.get("export_target", "ultralytics_only"))
            idx = dialog.export_target_combo.findData(export_target)
            if idx >= 0:
                dialog.export_target_combo.setCurrentIndex(idx)

            dialog.generate_train_script_checkbox.setChecked(bool(export_cfg.get("generate_train_script", True)))
            script_type = str(export_cfg.get("train_script_type", "ultralytics"))
            idx = dialog.train_script_type_combo.findData(script_type)
            if idx >= 0:
                dialog.train_script_type_combo.setCurrentIndex(idx)

            dialog.generate_ultralytics_script_checkbox.setChecked(bool(export_cfg.get("generate_ultralytics_script", True)))
            dialog.ultra_model_edit.setText(str(export_cfg.get("ultra_model", dialog.ultra_model_edit.text())))
            dialog.ultra_epochs_spin.setValue(int(export_cfg.get("ultra_epochs", dialog.ultra_epochs_spin.value())))
            dialog.ultra_imgsz_spin.setValue(int(export_cfg.get("ultra_imgsz", dialog.ultra_imgsz_spin.value())))
            dialog.ultra_batch_spin.setValue(int(export_cfg.get("ultra_batch", dialog.ultra_batch_spin.value())))
            dialog.ultra_device_combo.setCurrentText(str(export_cfg.get("ultra_device", dialog.ultra_device_combo.currentText())))
            dialog.ultra_workers_spin.setValue(int(export_cfg.get("ultra_workers", dialog.ultra_workers_spin.value())))
            dialog.ultra_project_edit.setText(str(export_cfg.get("ultra_project", dialog.ultra_project_edit.text())))
            dialog.ultra_name_edit.setText(str(export_cfg.get("ultra_name", dialog.ultra_name_edit.text())))

            dialog.generate_legacy_script_checkbox.setChecked(bool(export_cfg.get("generate_legacy_script", True)))
            dialog.generate_yolov5_bat_checkbox.setChecked(bool(export_cfg.get("generate_yolov5_bat", True)))
            dialog.yolov5_root_edit.setText(str(export_cfg.get("yolov5_root", "")))
            dialog.legacy_export_base_dir_edit.setText(str(export_cfg.get("legacy_export_base_dir", "")))
            dialog.legacy_weights_edit.setText(str(export_cfg.get("legacy_weights", "yolov5s.pt")))
            dialog.legacy_epochs_spin.setValue(int(export_cfg.get("legacy_epochs", dialog.legacy_epochs_spin.value())))
            dialog.legacy_imgsz_spin.setValue(int(export_cfg.get("legacy_imgsz", dialog.legacy_imgsz_spin.value())))
            dialog.legacy_batch_spin.setValue(int(export_cfg.get("legacy_batch", dialog.legacy_batch_spin.value())))
            dialog.legacy_device_combo.setCurrentText(str(export_cfg.get("legacy_device", dialog.legacy_device_combo.currentText())))
            dialog.legacy_workers_spin.setValue(int(export_cfg.get("legacy_workers", dialog.legacy_workers_spin.value())))
            dialog.legacy_project_edit.setText(str(export_cfg.get("legacy_project", dialog.legacy_project_edit.text())))
            dialog.legacy_name_edit.setText(str(export_cfg.get("legacy_name", dialog.legacy_name_edit.text())))
            dialog._update_legacy_export_preview()
            dialog._update_target_ui()

            if dialog.exec() != QDialog.Accepted:
                return

            options = dialog.get_options()

            training_state = project_data.get("training_state", {}) or {}

            export_info = self.dataset_manager.export_yolo_dataset(
                val_ratio=float(options["val_ratio"]),
                split_seed=int(options["split_seed"]),
                dataset_dir_name=str(options["dataset_dir_name"]),

                generate_train_script=bool(options["generate_train_script"]),
                train_script_type=str(options["train_script_type"]),
                train_model=str(options["train_model"]),
                train_epochs=int(options["train_epochs"]),
                train_imgsz=int(options["train_imgsz"]),
                train_batch=int(options["train_batch"]),
                train_device=str(options["train_device"]),
                train_workers=int(options["train_workers"]),
                train_project=str(options["train_project"]),
                train_name=str(options["train_name"]),

                export_target=str(options["export_target"]),
                generate_ultralytics_script=bool(options["generate_ultralytics_script"]),
                ultra_model=str(options["ultra_model"]),
                ultra_epochs=int(options["ultra_epochs"]),
                ultra_imgsz=int(options["ultra_imgsz"]),
                ultra_batch=int(options["ultra_batch"]),
                ultra_device=str(options["ultra_device"]),
                ultra_workers=int(options["ultra_workers"]),
                ultra_project=str(options["ultra_project"]),
                ultra_name=str(options["ultra_name"]),

                ultra_train_mode=str(train_cfg.get("train_mode", "new")),
                ultra_custom_model_path=str(train_cfg.get("custom_model_path", "")),
                ultra_resume_checkpoint=str(train_cfg.get("resume_checkpoint", "")),
                ultra_auto_use_current_best=bool(training_state.get("auto_use_current_best", True)),
                ultra_current_best_model=str(training_state.get("current_best_model", "")),

                generate_legacy_script=bool(options["generate_legacy_script"]),
                generate_yolov5_bat=bool(options["generate_yolov5_bat"]),
                yolov5_root=str(options["yolov5_root"]),
                legacy_export_dir=str(options["legacy_export_dir"]),
                legacy_weights=str(options["legacy_weights"]),
                legacy_epochs=int(options["legacy_epochs"]),
                legacy_imgsz=int(options["legacy_imgsz"]),
                legacy_batch=int(options["legacy_batch"]),
                legacy_device=str(options["legacy_device"]),
                legacy_workers=int(options["legacy_workers"]),
                legacy_project=str(options["legacy_project"]),
                legacy_name=str(options["legacy_name"]),
            )

            project_data["export_config"] = dict(options)
            self.project_manager.update_export_config(dict(options))
            self.show_project_info(project_data)

            message = self._build_export_success_message(export_info)
            QMessageBox.information(self, "导出成功", message)
        except Exception as e:
            QMessageBox.critical(self, "导出失败", str(e))

    def _build_export_success_message(self, export_info: dict[str, Any]) -> str:
        export_target = str(export_info.get("export_target", "") or "")
        total_images = export_info.get("total_images", 0)
        train_count = export_info.get("train_count", 0)
        val_count = export_info.get("val_count", 0)
        classes_txt_path = export_info.get("classes_txt_path", "")
        generated_yaml_files = export_info.get("generated_yaml_files", []) or []
        generated_scripts = export_info.get("generated_scripts", []) or []
        warnings = export_info.get("warnings", []) or []

        lines: list[str] = []
        lines.append("YOLO 数据集导出完成。")
        lines.append("")
        lines.append("【数据集统计】")
        lines.append(f"总图片数：{total_images}")
        lines.append(f"训练集数量：{train_count}")
        lines.append(f"验证集数量：{val_count}")
        lines.append(f"classes.txt：{classes_txt_path}")

        if generated_yaml_files:
            lines.append("")
            lines.append("【生成的 YAML 文件】")
            for path in generated_yaml_files:
                lines.append(str(path))

        train_cfg = (self.project_manager.current_project or {}).get("train_config", {}) or {}
        current_train_mode = str(train_cfg.get("train_mode", "new") or "new")
        ultra_export_root = export_info.get("ultra_export_root")
        legacy_export_root = export_info.get("legacy_export_root")

        if export_target in {"ultralytics_only", "both"} and ultra_export_root:
            lines.append("")
            lines.append("【Ultralytics 训练包】")
            lines.append(f"导出目录：{ultra_export_root}")
            lines.append(f"训练模式：{current_train_mode}")

            ultra_yaml = ""
            ultra_script = ""
            for path in generated_yaml_files:
                path_str = str(path)
                if path_str.endswith("dataset.yaml") and str(ultra_export_root) in path_str:
                    ultra_yaml = path_str
                    break
            for path in generated_scripts:
                path_str = str(path)
                if path_str.endswith("train_ultralytics.py") and str(ultra_export_root) in path_str:
                    ultra_script = path_str
                    break

            if ultra_yaml:
                lines.append(f"dataset.yaml：{ultra_yaml}")
            if ultra_script:
                lines.append(f"训练脚本：{ultra_script}")

            lines.append("说明：该训练包可直接用于 YOLOv8 / YOLOv5u / YOLO11。")

        if export_target in {"legacy_yolov5_only", "both"} and legacy_export_root:
            lines.append("")
            lines.append("【Legacy YOLOv5 训练包】")
            lines.append(f"导出目录：{legacy_export_root}")

            legacy_yaml = ""
            legacy_script = ""
            legacy_bat = ""

            for path in generated_yaml_files:
                path_str = str(path)
                if path_str.endswith("dataset_yolov5.yaml") and str(legacy_export_root) in path_str:
                    legacy_yaml = path_str
                    break

            for path in generated_scripts:
                path_str = str(path)
                if path_str.endswith("train_yolov5.py") and str(legacy_export_root) in path_str:
                    legacy_script = path_str
                if path_str.endswith("run_train_yolov5.bat") and str(legacy_export_root) in path_str:
                    legacy_bat = path_str

            if legacy_yaml:
                lines.append(f"dataset_yolov5.yaml：{legacy_yaml}")
            if legacy_script:
                lines.append(f"训练脚本：{legacy_script}")
            if legacy_bat:
                lines.append(f"批处理脚本：{legacy_bat}")

            lines.append("运行方式：")
            lines.append("1. 进入 Legacy YOLOv5 训练包导出目录")
            lines.append("2. 执行：python train_yolov5.py")
            if legacy_bat:
                lines.append("3. 或双击运行：run_train_yolov5.bat")

        if warnings:
            lines.append("")
            lines.append("【警告】")
            for w in warnings:
                lines.append(str(w))

        return "\n".join(lines)

    def _build_import_success_message(
        self,
        inspect_result: dict[str, Any],
        import_result: dict[str, Any],
        overwrite_class_names: bool,
    ) -> str:
        dataset_root = import_result.get("dataset_root", "")
        layout_type = inspect_result.get("layout_type", "")
        has_dataset_yaml = bool(inspect_result.get("has_dataset_yaml", False))
        class_names = import_result.get("class_names", []) or []

        imported_count = import_result.get("imported_count", 0)
        renamed_count = import_result.get("renamed_count", 0)
        missing_label_count = import_result.get("missing_label_count", 0)
        missing_image_count = import_result.get("missing_image_count", 0)

        has_train = inspect_result.get("has_train", False)
        has_val = inspect_result.get("has_val", False)
        train_image_count = inspect_result.get("train_image_count", 0)
        val_image_count = inspect_result.get("val_image_count", 0)
        flat_image_count = inspect_result.get("flat_image_count", 0)

        lines: list[str] = []
        lines.append("YOLO 数据集导入完成。")
        lines.append("")
        lines.append("【数据集来源】")
        lines.append(f"根目录：{dataset_root}")
        lines.append(f"布局类型：{layout_type}")
        lines.append(f"dataset.yaml：{'有' if has_dataset_yaml else '无'}")

        lines.append("")
        lines.append("【检测结果】")
        lines.append(f"类别数：{len(class_names)}")
        lines.append(f"类别名：{', '.join(str(x) for x in class_names) if class_names else '(未检测到)'}")
        lines.append(f"has_train：{has_train}")
        lines.append(f"has_val：{has_val}")
        lines.append(f"train 图片数：{train_image_count}")
        lines.append(f"val 图片数：{val_image_count}")
        lines.append(f"flat 图片数：{flat_image_count}")

        lines.append("")
        lines.append("【导入统计】")
        lines.append(f"成功导入图片数：{imported_count}")
        lines.append(f"自动重命名数量：{renamed_count}")
        lines.append(f"缺失标签图片数：{missing_label_count}")
        lines.append(f"缺失图片标签数：{missing_image_count}")

        lines.append("")
        lines.append("【类别处理】")
        if overwrite_class_names and class_names:
            lines.append("已使用外部 dataset.yaml 覆盖当前项目类别。")
        else:
            lines.append("未覆盖当前项目类别。")

        imported_names = import_result.get("imported_names", []) or []
        if imported_names:
            lines.append("")
            lines.append("【导入后的操作】")
            lines.append("已自动定位到第一张新导入图片。")

        return "\n".join(lines)

    def _build_import_dataset_summary_text(
        self,
        options: dict[str, Any],
        inspect_result: dict[str, Any],
    ) -> str:
        class_names = inspect_result.get("class_names", []) or []
        class_names_text = ", ".join(str(x) for x in class_names) if class_names else "(未检测到)"

        return (
            f"dataset_root: {options.get('dataset_root', '')}\n"
            f"layout_type: {inspect_result.get('layout_type', '')}\n"
            f"has_dataset_yaml: {inspect_result.get('has_dataset_yaml', False)}\n"
            f"class_count: {inspect_result.get('class_count', 0)}\n"
            f"class_names: {class_names_text}\n"
            f"import_train: {options.get('import_train', True)}\n"
            f"import_val: {options.get('import_val', True)}\n"
            f"overwrite_class_names: {options.get('overwrite_class_names', False)}"
        )

    def sync_latest_training_outputs(self, silent: bool = True) -> dict[str, Any]:
        if self.project_manager.current_project is None:
            return {"updated": False, "message": "当前项目未加载"}

        try:
            result = ModelManager.sync_latest_from_runs(self.project_manager.current_project)
            if result.get("updated"):
                self.show_project_info(self.project_manager.current_project)

                if self.train_log_dialog is not None:
                    self.train_log_dialog.set_summary(
                        self.train_log_dialog.summary_label.text()
                        + "\n\n"
                        + f"current_best_model: {result.get('best_model', '')}"
                    )

                if not silent:
                    QMessageBox.information(
                        self,
                        "同步成功",
                        "已同步最新训练结果。\n\n"
                        f"版本模型: {result.get('best_version', '')}\n"
                        f"{result.get('best_model_versioned', '')}\n\n"
                        f"best_current.pt:\n{result.get('best_model', '')}\n\n"
                        f"last_train.pt:\n{result.get('last_checkpoint', '')}"
                    )
            else:
                if not silent:
                    QMessageBox.information(self, "提示", result.get("message", "没有可同步的训练结果"))
            return result
        except Exception as e:
            if not silent:
                QMessageBox.critical(self, "同步失败", str(e))
            return {"updated": False, "message": str(e)}

    def import_external_model_to_project(self) -> None:
        if self.project_manager.current_project is None:
            QMessageBox.warning(self, "提示", "请先新建或打开一个项目")
            return

        model_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择外部模型文件",
            "",
            "PyTorch Model (*.pt)",
        )
        if not model_path:
            return

        try:
            result = ModelManager.import_external_model(
                self.project_manager.current_project,
                model_path=model_path,
                copy_into_project=True,
                set_as_current_best=True,
            )
            self.show_project_info(self.project_manager.current_project or {})
            QMessageBox.information(
                self,
                "导入成功",
                "外部模型已导入当前项目，并已设置为 current_best_model。\n\n"
                f"{result.get('model_path', '')}\n\n"
                "现在你可以直接使用“继续微调 finetune”模式。"
            )
        except Exception as e:
            QMessageBox.critical(self, "导入模型失败", str(e))

    def _ensure_train_log_dialog(self) -> TrainLogDialog:
        if self.train_log_dialog is None:
            self.train_log_dialog = TrainLogDialog(self)
            self.train_log_dialog.stop_requested.connect(self.stop_yolo_training)
            self.train_log_dialog.sync_requested.connect(lambda: self.sync_latest_training_outputs(silent=False))
        return self.train_log_dialog

    def stop_yolo_training(self) -> None:
        if self.train_process is None:
            return
        if self.train_process.state() != QProcess.NotRunning:
            self.train_process.kill()

    def _decode_process_output(self, data: bytes) -> str:
        if not data:
            return ""

        for encoding in ("utf-8", locale.getpreferredencoding(False), "gbk"):
            try:
                return data.decode(encoding)
            except Exception:
                continue

        return data.decode("utf-8", errors="ignore")

    def _sanitize_terminal_text(self, text: str) -> str:
        if not text:
            return ""

        text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")
        text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)

        return text

    def _append_train_log(self, text: str) -> None:
        dialog = self._ensure_train_log_dialog()
        dialog.append_log(text)

    def _build_train_summary_text(self, spec: dict[str, Any], dataset_yaml_path: Path) -> str:
        lines = [
            f"train_backend: {spec.get('train_backend', 'ultralytics')}",
            f"supported_family: {spec.get('supported_family', 'YOLOv8 / YOLOv5u / YOLO11')}",
            f"训练模式: {spec.get('mode', '')}",
            f"data_yaml: {dataset_yaml_path}",
            f"device: {spec.get('device', '')}",
        ]

        if spec.get("mode") == "resume":
            lines.append(f"custom_model_path: {spec.get('custom_model_path', '')}")
            lines.append(f"resume_checkpoint: {spec.get('resume_checkpoint', '')}")
            lines.append(f"effective_model_source: {spec.get('effective_model_source', '')}")
            lines.append(f"expected_run_dir: {spec.get('expected_run_dir', '')}")
        else:
            lines.append(f"base_model_raw: {spec.get('base_model_raw', '')}")
            lines.append(f"base_model: {spec.get('base_model', '')}")
            lines.append(f"custom_model_path: {spec.get('custom_model_path', '')}")
            lines.append(f"effective_model: {spec.get('effective_model', '')}")
            lines.append(f"effective_model_source: {spec.get('effective_model_source', '')}")
            lines.append(f"epochs: {spec.get('epochs', '')}")
            lines.append(f"imgsz: {spec.get('imgsz', '')}")
            lines.append(f"batch: {spec.get('batch', '')}")
            lines.append(f"run_name: {spec.get('run_name', '')}")
            lines.append(f"expected_run_dir: {spec.get('expected_run_dir', '')}")

        return "\n".join(lines)

    def on_train_process_ready_read(self) -> None:
        if self.train_process is None:
            return

        data = self.train_process.readAllStandardOutput().data()
        if not data:
            return

        text = self._decode_process_output(data)
        text = self._sanitize_terminal_text(text)

        if text.strip():
            self._append_train_log(text)

    def on_train_process_finished(self, exit_code: int, exit_status) -> None:
        dialog = self._ensure_train_log_dialog()
        ok = exit_code == 0
        dialog.mark_finished(ok)

        if ok:
            self._append_train_log("\n[INFO] 训练进程结束，开始自动同步 best/last 到项目模型目录...\n")
            sync_result = self.sync_latest_training_outputs(silent=True)
            if sync_result.get("updated"):
                self._append_train_log(f"[INFO] 已同步 current_best_model: {sync_result.get('best_model', '')}\n")
                self.show_project_info(self.project_manager.current_project or {})
                QMessageBox.information(
                    self,
                    "训练完成",
                    "训练完成，并已自动同步 best/last 到项目 models 目录。\n\n"
                    f"current_best_model:\n{sync_result.get('best_model', '')}"
                )
            else:
                self._append_train_log(f"[WARN] 自动同步失败: {sync_result.get('message', '')}\n")
                QMessageBox.warning(
                    self,
                    "训练完成",
                    "训练进程已结束，但未自动同步到项目模型目录。\n\n"
                    f"{sync_result.get('message', '')}"
                )
        else:
            self._append_train_log(f"\n[ERROR] 训练进程结束，exit_code={exit_code}\n")
            QMessageBox.warning(self, "训练结束", f"训练失败或被中断，exit_code={exit_code}")

        self.train_process = None
        self.last_train_spec = None

    def resolve_train_model_path(self) -> str:
        project_data = self.project_manager.current_project or {}
        train_cfg = project_data.get("train_config", {})
        training_state = project_data.get("training_state", {}) or {}

        if bool(training_state.get("auto_use_current_best", True)):
            current_best = str(training_state.get("current_best_model", "") or "").strip()
            if current_best and Path(current_best).exists():
                return current_best

        custom_model = str(train_cfg.get("custom_model_path", "") or "").strip()
        if custom_model and Path(custom_model).exists():
            return custom_model

        return str(train_cfg.get("model", "yolov8n.pt"))

    def start_yolo_training(self) -> None:
        if self.project_manager.current_project is None or self.dataset_manager is None:
            QMessageBox.warning(self, "提示", "请先新建或打开一个项目")
            return

        if self.train_process is not None and self.train_process.state() != QProcess.NotRunning:
            QMessageBox.information(self, "提示", "当前已有训练任务在运行")
            return

        try:
            project_data = self.project_manager.current_project
            train_cfg = project_data.get("train_config", {})

            if not train_cfg:
                QMessageBox.warning(self, "提示", "请先设置训练参数")
                return

            export_info = self.dataset_manager.export_yolo_dataset(
                val_ratio=float(train_cfg.get("val_ratio", 0.2)),
                split_seed=int(train_cfg.get("split_seed", 42)),
                dataset_dir_name=str(train_cfg.get("dataset_dir_name", "yolo_dataset")),
            )

            runtime_dataset_yaml_path = export_info.get("runtime_dataset_yaml_path")
            if not runtime_dataset_yaml_path:
                raise ValueError("未生成软件内训练专用的 runtime dataset yaml")

            runtime_dataset_yaml_path = Path(runtime_dataset_yaml_path).resolve()

            self.train_manager = TrainManager(project_data)
            cmd, spec = self.train_manager.build_train_command(runtime_dataset_yaml_path)
            self.last_train_spec = spec

            dialog = self._ensure_train_log_dialog()
            dialog.clear_log()
            dialog.set_summary(self._build_train_summary_text(spec, runtime_dataset_yaml_path))
            dialog.mark_running()
            dialog.show()
            dialog.raise_()
            dialog.activateWindow()

            self._append_train_log("[INFO] 开始训练\n")
            self._append_train_log(f"[INFO] 命令: {' '.join(cmd)}\n\n")

            self.train_process = QProcess(self)
            self.train_process.setProgram(cmd[0])
            self.train_process.setArguments(cmd[1:])
            self.train_process.setWorkingDirectory(str(Path(project_data["project_root"])))
            self.train_process.setProcessChannelMode(QProcess.MergedChannels)

            self.train_process.readyReadStandardOutput.connect(self.on_train_process_ready_read)
            self.train_process.finished.connect(self.on_train_process_finished)
            self.train_process.start()

            if not self.train_process.waitForStarted(3000):
                self.train_process = None
                dialog.mark_finished(False)
                QMessageBox.critical(self, "训练启动失败", "QProcess 启动失败")
                return

        except Exception as e:
            QMessageBox.critical(self, "训练启动失败", str(e))

    def _resolve_prelabel_image_names(self, range_mode: str, skip_existing: bool) -> list[str]:
        if self.dataset_manager is None:
            return []

        if range_mode == "current":
            if self.current_image_path is None:
                return []
            image_names = [self.current_image_path.name]
        elif range_mode == "unlabeled":
            image_names = [name for name in self.dataset_manager.list_images() if not self.dataset_manager.has_annotation(name)]
        else:
            image_names = self.dataset_manager.list_images()

        if skip_existing and range_mode != "current":
            image_names = [name for name in image_names if not self.dataset_manager.has_annotation(name)]

        return image_names

    def start_prelabel(self) -> None:
        if self.project_manager.current_project is None or self.dataset_manager is None:
            QMessageBox.warning(self, "提示", "请先新建或打开一个项目")
            return

        project_data = self.project_manager.current_project
        prelabel_config = project_data.get("prelabel_config", {}) or {}
        current_best_model = ModelManager.get_current_best_model(project_data)
        default_model_path = (
            str(prelabel_config.get("last_model_path", "") or "").strip()
            or current_best_model
            or str(project_data.get("train_config", {}).get("model", ""))
        )

        model_items = ModelManager.list_available_models(project_data)

        dialog = PrelabelDialog(
            model_items=model_items,
            default_model_path=default_model_path,
            default_conf=float(prelabel_config.get("conf", 0.25)),
            default_iou=float(prelabel_config.get("iou", 0.45)),
            default_skip_existing=bool(prelabel_config.get("skip_existing", True)),
            default_backend_type=str(prelabel_config.get("backend_type", "ultralytics")),
            parent=self,
        )
        if dialog.exec() != QDialog.Accepted:
            return

        options = dialog.get_options()
        model_path = options["model_path"]

        if not model_path:
            QMessageBox.warning(self, "提示", "请选择模型文件")
            return
        if not Path(model_path).exists():
            QMessageBox.warning(self, "提示", f"模型不存在: {model_path}")
            return
        if not self.class_names:
            QMessageBox.warning(self, "提示", "当前项目没有类别定义")
            return

        image_names = self._resolve_prelabel_image_names(options["range_mode"], options["skip_existing"])
        if not image_names:
            QMessageBox.information(self, "提示", "没有需要预标注的图片")
            return

        project_data["prelabel_config"] = {
            "last_model_path": model_path,
            "backend_type": options["backend_type"],
            "conf": options["conf"],
            "iou": options["iou"],
            "skip_existing": options["skip_existing"],
        }
        self.project_manager.save_current_project()
        self.show_project_info(project_data)

        image_paths = [str(self.dataset_manager.get_image_path(name)) for name in image_names]

        self.prelabel_thread = QThread(self)
        self.prelabel_worker = PrelabelWorker(
            image_paths=image_paths,
            model_path=model_path,
            project_class_names=self.class_names[:],
            conf=float(options["conf"]),
            iou=float(options["iou"]),
            backend_type=str(options.get("backend_type", "ultralytics")),
        )
        self.prelabel_worker.moveToThread(self.prelabel_thread)

        self.prelabel_thread.started.connect(self.prelabel_worker.run)
        self.prelabel_worker.progress.connect(self.on_prelabel_progress)
        self.prelabel_worker.image_done.connect(self.on_prelabel_image_done)
        self.prelabel_worker.error.connect(self.on_prelabel_error)
        self.prelabel_worker.log.connect(self.on_prelabel_log)
        self.prelabel_worker.finished.connect(self.on_prelabel_finished)

        self.prelabel_worker.finished.connect(self.prelabel_thread.quit)
        self.prelabel_worker.finished.connect(self.prelabel_worker.deleteLater)
        self.prelabel_thread.finished.connect(self.prelabel_thread.deleteLater)

        self.prelabel_action.setEnabled(False)
        self.info_label.setText("预标注启动中：正在准备图片和模型...")
        self.statusBar().showMessage("预标注启动中：正在创建后台任务...", 5000)
        self.prelabel_thread.start()

    def on_prelabel_log(self, text: str) -> None:
        text = str(text or "").strip()
        if not text:
            return

        print(text)
        self.info_label.setText(text)
        self.statusBar().showMessage(text, 5000)

    def on_prelabel_progress(self, current: int, total: int, image_name: str) -> None:
        self.info_label.setText(f"预标注中：{current}/{total} - {image_name}")

    def on_prelabel_image_done(self, image_name: str, boxes: object) -> None:
        if self.dataset_manager is None:
            return

        try:
            box_list = list(boxes or [])
            self.dataset_manager.save_image_annotations(image_name, box_list)
            self.update_image_status_index_for_one(image_name)

            # 只有当前正在显示的图片，才更新画布和当前项状态
            if self.current_image_path is not None and self.current_image_path.name == image_name:
                self.canvas_widget.set_current_annotations(box_list)
                self.update_current_image_item_status()

        except Exception as e:
            QMessageBox.critical(self, "预标注保存失败", f"{image_name}\n{e}")

    def on_prelabel_error(self, image_name: str, message: str) -> None:
        log_text = f"[预标注失败] {image_name}: {message}"
        print(log_text)
        self.statusBar().showMessage(log_text, 5000)

    def on_prelabel_finished(self, summary: object) -> None:
        self.prelabel_action.setEnabled(True)
        self.prelabel_worker = None
        self.prelabel_thread = None

        data = dict(summary or {})

        # 批量预标注结束后，再统一刷新一次界面
        self.show_project_info(self.project_manager.current_project or {})
        self.refresh_image_list()

        if not data.get("ok", False):
            self.statusBar().showMessage(f"预标注失败：{data.get('message', '未知错误')}", 8000)
            QMessageBox.critical(self, "预标注失败", str(data.get("message", "未知错误")))
            return

        self.statusBar().showMessage(
            "预标注完成：总数={}，成功={}，失败={}，未匹配类别跳过={}".format(
                data.get("total", 0),
                data.get("success_count", 0),
                data.get("error_count", 0),
                data.get("skipped_class_count", 0),
            ),
            8000,
        )

        QMessageBox.information(
            self,
            "预标注完成",
            "总数：{}\n成功：{}\n失败：{}\n未匹配类别跳过：{}".format(
                data.get("total", 0),
                data.get("success_count", 0),
                data.get("error_count", 0),
                data.get("skipped_class_count", 0),
            ),
        )

    def _ensure_export_log_dialog(self) -> ExportLogDialog:
        if self.export_log_dialog is None:
            self.export_log_dialog = ExportLogDialog(self)
        return self.export_log_dialog

    def _ensure_import_dataset_log_dialog(self) -> ImportYoloDatasetLogDialog:
        if self.import_dataset_log_dialog is None:
            self.import_dataset_log_dialog = ImportYoloDatasetLogDialog(self)
        return self.import_dataset_log_dialog

    def _append_export_log(self, text: str) -> None:
        dialog = self._ensure_export_log_dialog()
        dialog.append_log(text)

    def _build_export_summary_text(self, options: dict[str, Any]) -> str:
        return (
            f"model_path: {options.get('model_path', '')}\n"
            f"format: {options.get('export_format', '')}\n"
            f"output_dir: {options.get('output_dir', '')}\n"
            f"imgsz: {options.get('imgsz', '')}\n"
            f"device: {options.get('device', '')}\n"
            f"half: {options.get('half', False)}\n"
            f"int8: {options.get('int8', False)}"
        )

    def export_model_dialog(self) -> None:
        if self.export_thread is not None and self.export_thread.isRunning():
            QMessageBox.information(self, "提示", "当前已有模型导出任务在运行")
            return

        project_data = self.project_manager.current_project
        model_items = ExportManager.list_available_models(project_data)
        default_model_path = ""
        if project_data is not None:
            default_model_path = ModelManager.get_current_best_model(project_data) or str(project_data.get("train_config", {}).get("model", ""))

        default_output_dir = ExportManager.get_default_export_dir(project_data)

        dialog = ExportDialog(
            model_items=model_items,
            default_model_path=default_model_path,
            default_output_dir=default_output_dir,
            parent=self,
        )
        if dialog.exec() != QDialog.Accepted:
            return

        options = dialog.get_options()
        if not options.get("model_path"):
            QMessageBox.warning(self, "提示", "请选择要导出的模型")
            return
        if not options.get("output_dir"):
            QMessageBox.warning(self, "提示", "请选择导出目录")
            return

        log_dialog = self._ensure_export_log_dialog()
        log_dialog.clear_log()
        log_dialog.set_summary(self._build_export_summary_text(options))
        log_dialog.mark_running()
        log_dialog.show()
        log_dialog.raise_()
        log_dialog.activateWindow()

        self.export_thread = QThread(self)
        self.export_worker = ExportWorker(
            model_path=options["model_path"],
            export_format=options["export_format"],
            output_dir=options["output_dir"],
            imgsz=int(options["imgsz"]),
            device=str(options["device"]),
            half=bool(options["half"]),
            int8=bool(options["int8"]),
        )
        self.export_worker.moveToThread(self.export_thread)

        self.export_thread.started.connect(self.export_worker.run)
        self.export_worker.log.connect(self._append_export_log)
        self.export_worker.error.connect(self.on_export_error)
        self.export_worker.finished.connect(self.on_export_finished)

        self.export_worker.finished.connect(self.export_thread.quit)
        self.export_worker.finished.connect(self.export_worker.deleteLater)
        self.export_thread.finished.connect(self.export_thread.deleteLater)

        self.export_model_action.setEnabled(False)
        self.export_thread.start()

    def on_export_error(self, message: str) -> None:
        self._append_export_log(f"[ERROR] {message}\n")

    def on_export_finished(self, result: dict[str, Any]) -> None:
        dialog = self._ensure_export_log_dialog()

        ok = bool(result.get("ok", False))
        result_path = str(result.get("result_path", "") or "").strip()
        actual_result_path = str(result.get("actual_result_path", "") or "").strip()
        final_exists = bool(result_path) and Path(result_path).exists()

        if ok and final_exists:
            dialog.mark_finished(True)
            self._append_export_log(
                "\n[INFO] 导出完成\n"
                f"[INFO] resolved_device: {result.get('resolved_device', '')}\n"
                f"[INFO] actual_result_path: {actual_result_path}\n"
                f"[INFO] copied_to: {result_path}\n"
            )
            QMessageBox.information(
                self,
                "导出完成",
                "模型导出完成。\n\n"
                f"格式: {result.get('format', '')}\n"
                f"实际导出源路径:\n{actual_result_path}\n\n"
                f"最终输出路径:\n{result_path}"
            )
        else:
            dialog.mark_finished(False)
            self._append_export_log(
                "\n[ERROR] 导出结果校验失败\n"
                f"[ERROR] actual_result_path: {actual_result_path}\n"
                f"[ERROR] result_path: {result_path}\n"
            )
            QMessageBox.critical(
                self,
                "导出失败",
                "导出流程结束，但最终输出文件不存在或校验失败。\n\n"
                f"actual_result_path:\n{actual_result_path}\n\n"
                f"result_path:\n{result_path}\n\n"
                f"message:\n{result.get('message', '')}"
            )

        self.export_model_action.setEnabled(True)
        self.export_worker = None
        self.export_thread = None

    def on_import_dataset_progress(self, current: int, total: int, message: str) -> None:
        dialog = self._ensure_import_dataset_log_dialog()
        dialog.update_progress(current, total, message)
        self.info_label.setText(f"导入数据集中：{current}/{total} - {message}")

    def on_import_dataset_log(self, text: str) -> None:
        dialog = self._ensure_import_dataset_log_dialog()
        dialog.append_log(text)

    def on_import_dataset_error(self, message: str) -> None:
        dialog = self._ensure_import_dataset_log_dialog()
        dialog.append_log(f"[ERROR] {message}")

    def on_import_dataset_finished(self, result: dict[str, Any]) -> None:
        dialog = self._ensure_import_dataset_log_dialog()
        ok = bool(result.get("ok", False))
        dialog.mark_finished(ok)

        self.import_existing_yolo_dataset_action.setEnabled(True)
        self.import_dataset_worker = None
        self.import_dataset_thread = None

        if not ok:
            QMessageBox.critical(self, "导入失败", str(result.get("message", "未知错误")))
            self.show_project_info(self.project_manager.current_project or {})
            return

        project_data = self.project_manager.current_project or {}
        options = self.pending_import_options or {}
        inspect_result = self.pending_import_inspect_result or {}

        project_data["import_dataset_config"] = dict(options)

        imported_class_names = result.get("class_names", []) or []
        if bool(options.get("overwrite_class_names", False)) and imported_class_names:
            project_data["class_names"] = imported_class_names

        try:
            self.project_manager.save_current_project()
        except Exception:
            pass

        self.show_project_info(project_data)
        imported_names = result.get("imported_names", []) or []
        self.update_image_status_index_for_many(imported_names)

        self.refresh_class_list(project_data.get("class_names", []))
        self.refresh_image_list()

        imported_names = result.get("imported_names", []) or []
        if imported_names:
            target_name = imported_names[0]
            for i in range(self.image_list_widget.count()):
                item = self.image_list_widget.item(i)
                if item.data(Qt.UserRole) == target_name:
                    self.image_list_widget.setCurrentItem(item)
                    self.on_image_item_clicked(item)
                    break

        message = self._build_import_success_message(
            inspect_result=inspect_result,
            import_result=result,
            overwrite_class_names=bool(options.get("overwrite_class_names", False)),
        )
        QMessageBox.information(self, "导入完成", message)

        self.pending_import_options = None
        self.pending_import_inspect_result = None

    def show_shortcuts_help(self) -> None:
        text = (
            "项目快捷键说明\n\n"
            "图片浏览\n"
            "A：上一张图片\n"
            "D：下一张图片\n\n"
            "模式与保存\n"
            "Space：切换画框 / 选择模式\n"
            "C：显示/隐藏参考线\n"
            "Ctrl+S：保存当前图片标注\n"
            "Enter：将当前图片所有 A 框确认成 M\n\n"
            "类别切换\n"
            "数字键 0~9：切换到类别 0~9\n"
            "小键盘 0~9：切换到类别 0~9\n\n"
            "标注效率\n"
            "Delete：删除当前选择框\n"
            "Ctrl+Shift+V：复制上一张图片标注到当前图片\n"
            "Ctrl+Delete：删除当前图片所有 auto 框\n"
            "Ctrl+Z：撤销\n"
            "Ctrl+Y：重做\n\n"
            "训练 / 部署\n"
            "Ctrl+E：打开模型导出\n"
        )
        QMessageBox.information(self, "快捷键说明", text)

    def closeEvent(self, event) -> None:
        self._save_window_layout()

        if self.batch_review_thread is not None and self.batch_review_thread.isRunning():
            QMessageBox.warning(self, "提示", "当前一键全部审核仍在进行中，请等待完成后再退出。")
            event.ignore()
            return

        if self.export_thread is not None and self.export_thread.isRunning():
            QMessageBox.warning(self, "提示", "当前模型导出仍在进行中，请等待导出完成后再退出。")
            event.ignore()
            return

        if self.import_dataset_thread is not None and self.import_dataset_thread.isRunning():
            QMessageBox.warning(self, "提示", "当前 YOLO 数据集导入仍在进行中，请等待导入完成后再退出。")
            event.ignore()
            return

        if self.train_process is not None and self.train_process.state() != QProcess.NotRunning:
            reply = QMessageBox.question(
                self,
                "确认退出",
                "当前训练仍在进行中，确定退出并终止训练吗？",
                QMessageBox.Yes | QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                event.ignore()
                return
            self.train_process.kill()
            self.train_process.waitForFinished(3000)

        super().closeEvent(event)