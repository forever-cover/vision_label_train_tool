# -*- coding: utf-8 -*-
from __future__ import annotations

from typing import List

from PySide6.QtWidgets import (
    QDialog,
    QGridLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from ui.video_extract_dialog import VideoExtractDialog
from ui.roi_draw_dialog import RoiDrawDialog
from ui.roi_crop_dialog import RoiCropDialog
from ui.rename_shuffle_dialog import RenameShuffleDialog
from ui.dataset_check_dialog import DatasetCheckDialog


class DataWizardDialog(QDialog):
    """
    数据制作向导。

    第一版采用“流程入口集中化”的方式，不强制用户一次性跑完整流程，避免中间目录尚未确定时造成误操作。
    """

    def __init__(self, parent=None, project_dir: str = "", current_image_path: str = "", class_names: List[str] | None = None) -> None:
        super().__init__(parent)
        self.project_dir = project_dir or ""
        self.current_image_path = current_image_path or ""
        self.class_names = list(class_names or [])

        self.setWindowTitle("数据制作向导")
        self.resize(760, 520)

        intro = QLabel(
            "推荐流程：视频抽帧 → 绘制ROI → ROI裁剪并同步标签 → 打乱重命名 → 数据集质量检查 → 导入/训练。\n"
            "下面按流程集中放置入口，适合现场人员按顺序操作。",
            self,
        )
        intro.setWordWrap(True)

        group = QGroupBox("数据制作流程", self)
        grid = QGridLayout(group)

        self.btn_extract = QPushButton("1. 视频抽帧", self)
        self.btn_draw_roi = QPushButton("2. 绘制 / 编辑 ROI", self)
        self.btn_crop = QPushButton("3. ROI 批量裁剪", self)
        self.btn_shuffle = QPushButton("4. 打乱与重命名", self)
        self.btn_check = QPushButton("5. 数据集质量检查", self)
        self.btn_close = QPushButton("关闭", self)

        self.btn_extract.setMinimumHeight(48)
        self.btn_draw_roi.setMinimumHeight(48)
        self.btn_crop.setMinimumHeight(48)
        self.btn_shuffle.setMinimumHeight(48)
        self.btn_check.setMinimumHeight(48)

        self.btn_extract.clicked.connect(self.open_video_extract)
        self.btn_draw_roi.clicked.connect(self.open_roi_draw)
        self.btn_crop.clicked.connect(self.open_roi_crop)
        self.btn_shuffle.clicked.connect(self.open_rename_shuffle)
        self.btn_check.clicked.connect(self.open_dataset_check)
        self.btn_close.clicked.connect(self.close)

        grid.addWidget(QLabel("从视频中抽取训练图片，支持模糊/相似帧过滤。", self), 0, 0)
        grid.addWidget(self.btn_extract, 0, 1)
        grid.addWidget(QLabel("在样例图片上绘制矩形 ROI，保存 roi.json。", self), 1, 0)
        grid.addWidget(self.btn_draw_roi, 1, 1)
        grid.addWidget(QLabel("按 ROI 批量裁剪图片，并可同步转换 YOLO txt 标签。", self), 2, 0)
        grid.addWidget(self.btn_crop, 2, 1)
        grid.addWidget(QLabel("随机打乱图片并统一命名，可同步复制 YOLO txt 标签。", self), 3, 0)
        grid.addWidget(self.btn_shuffle, 3, 1)
        grid.addWidget(QLabel("训练前检查图片、标签、类别、坐标等数据问题。", self), 4, 0)
        grid.addWidget(self.btn_check, 4, 1)

        root = QVBoxLayout(self)
        root.addWidget(intro)
        root.addWidget(group, 1)
        root.addWidget(self.btn_close)

    def open_video_extract(self) -> None:
        VideoExtractDialog(self, project_dir=self.project_dir).exec()

    def open_roi_draw(self) -> None:
        RoiDrawDialog(self, project_dir=self.project_dir, current_image_path=self.current_image_path).exec()

    def open_roi_crop(self) -> None:
        RoiCropDialog(self, project_dir=self.project_dir).exec()

    def open_rename_shuffle(self) -> None:
        RenameShuffleDialog(self, project_dir=self.project_dir).exec()

    def open_dataset_check(self) -> None:
        DatasetCheckDialog(self, project_dir=self.project_dir, class_names=self.class_names).exec()
