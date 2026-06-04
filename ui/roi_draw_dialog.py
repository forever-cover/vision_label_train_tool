# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtGui import QImage, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.preprocess_manager import default_project_roi_path, imread_unicode, save_roi_json


class RoiCanvas(QWidget):
    """矩形 ROI 绘制画布。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(640, 420)
        self.image_path = ""
        self.image = None
        self.pixmap = QPixmap()
        self.image_width = 0
        self.image_height = 0
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.start_pos = QPoint()
        self.end_pos = QPoint()
        self.drawing = False
        self.roi_rect_img = QRect()

    def load_image(self, path: str) -> bool:
        img = imread_unicode(path)
        if img is None:
            return False
        self.image = img
        self.image_path = path
        h, w = img.shape[:2]
        self.image_width = w
        self.image_height = h
        rgb = img[:, :, ::-1].copy()
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        self.pixmap = QPixmap.fromImage(qimg.copy())
        self.roi_rect_img = QRect()
        self.update()
        return True

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.black)
        if self.pixmap.isNull():
            painter.setPen(Qt.white)
            painter.drawText(self.rect(), Qt.AlignCenter, "请选择一张图片用于绘制 ROI")
            return

        area = self.rect()
        sx = area.width() / self.image_width
        sy = area.height() / self.image_height
        self.scale = min(sx, sy)
        draw_w = int(self.image_width * self.scale)
        draw_h = int(self.image_height * self.scale)
        self.offset_x = (area.width() - draw_w) // 2
        self.offset_y = (area.height() - draw_h) // 2

        target = QRect(self.offset_x, self.offset_y, draw_w, draw_h)
        painter.drawPixmap(target, self.pixmap)

        if not self.roi_rect_img.isNull():
            r = self.image_rect_to_widget_rect(self.roi_rect_img)
            pen = QPen(Qt.green, 2)
            painter.setPen(pen)
            painter.drawRect(r)
            painter.drawText(r.topLeft() + QPoint(4, -4), f"ROI {self.roi_rect_img.width()}x{self.roi_rect_img.height()}")

    def widget_to_image_point(self, p: QPoint) -> QPoint:
        x = int(round((p.x() - self.offset_x) / max(self.scale, 1e-9)))
        y = int(round((p.y() - self.offset_y) / max(self.scale, 1e-9)))
        x = max(0, min(x, self.image_width - 1))
        y = max(0, min(y, self.image_height - 1))
        return QPoint(x, y)

    def image_rect_to_widget_rect(self, r: QRect) -> QRect:
        x = int(round(r.x() * self.scale + self.offset_x))
        y = int(round(r.y() * self.scale + self.offset_y))
        w = int(round(r.width() * self.scale))
        h = int(round(r.height() * self.scale))
        return QRect(x, y, w, h)

    def mousePressEvent(self, event: QMouseEvent):
        if self.pixmap.isNull() or event.button() != Qt.LeftButton:
            return
        self.drawing = True
        self.start_pos = self.widget_to_image_point(event.position().toPoint())
        self.end_pos = self.start_pos
        self.roi_rect_img = QRect(self.start_pos, self.end_pos).normalized()
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent):
        if not self.drawing:
            return
        self.end_pos = self.widget_to_image_point(event.position().toPoint())
        self.roi_rect_img = QRect(self.start_pos, self.end_pos).normalized()
        self.update()

    def mouseReleaseEvent(self, event: QMouseEvent):
        if event.button() != Qt.LeftButton:
            return
        self.drawing = False
        self.end_pos = self.widget_to_image_point(event.position().toPoint())
        self.roi_rect_img = QRect(self.start_pos, self.end_pos).normalized()
        if self.roi_rect_img.width() < 2 or self.roi_rect_img.height() < 2:
            self.roi_rect_img = QRect()
        self.update()


class RoiDrawDialog(QDialog):
    """绘制 / 编辑矩形 ROI。"""

    def __init__(self, parent=None, project_dir: str = "", current_image_path: str = "") -> None:
        super().__init__(parent)
        self.project_dir = project_dir or ""
        self.setWindowTitle("绘制 / 编辑 ROI")
        self.resize(960, 680)

        self.canvas = RoiCanvas(self)
        self.info_label = QLabel("拖拽鼠标左键绘制矩形 ROI。", self)

        self.open_btn = QPushButton("选择图片", self)
        self.use_current_btn = QPushButton("使用当前图片", self)
        self.save_btn = QPushButton("保存 ROI", self)
        self.close_btn = QPushButton("关闭", self)

        self.use_current_btn.setEnabled(bool(current_image_path))
        self.current_image_path = current_image_path

        self.open_btn.clicked.connect(self.choose_image)
        self.use_current_btn.clicked.connect(self.load_current_image)
        self.save_btn.clicked.connect(self.save_roi)
        self.close_btn.clicked.connect(self.close)

        btns = QHBoxLayout()
        btns.addWidget(self.open_btn)
        btns.addWidget(self.use_current_btn)
        btns.addStretch(1)
        btns.addWidget(self.save_btn)
        btns.addWidget(self.close_btn)

        root = QVBoxLayout(self)
        root.addWidget(self.info_label)
        root.addWidget(self.canvas, 1)
        root.addLayout(btns)

        if current_image_path:
            self.canvas.load_image(current_image_path)

    def choose_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Image Files (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp);;All Files (*)")
        if path:
            if not self.canvas.load_image(path):
                QMessageBox.warning(self, "错误", "图片读取失败")

    def load_current_image(self) -> None:
        if self.current_image_path:
            if not self.canvas.load_image(self.current_image_path):
                QMessageBox.warning(self, "错误", "当前图片读取失败")

    def save_roi(self) -> None:
        if not self.canvas.image_path:
            QMessageBox.warning(self, "提示", "请先选择图片")
            return
        r = self.canvas.roi_rect_img
        if r.isNull() or r.width() < 2 or r.height() < 2:
            QMessageBox.warning(self, "提示", "请先绘制有效 ROI")
            return

        default_path = str(default_project_roi_path(self.project_dir)) if self.project_dir else str(Path(self.canvas.image_path).with_name("roi.json"))
        path, _ = QFileDialog.getSaveFileName(self, "保存 ROI 文件", default_path, "JSON Files (*.json)")
        if not path:
            return
        save_roi_json(
            path,
            self.canvas.image_path,
            self.canvas.image_width,
            self.canvas.image_height,
            r.left(),
            r.top(),
            r.right(),
            r.bottom(),
        )
        QMessageBox.information(self, "完成", f"ROI 已保存：\n{path}")
