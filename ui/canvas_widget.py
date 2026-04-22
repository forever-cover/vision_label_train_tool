from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, QRect, QPoint, Signal
from PySide6.QtGui import QPixmap, QPainter, QPen, QColor, QFont, QCursor, QKeyEvent
from PySide6.QtWidgets import QWidget


class CanvasWidget(QWidget):
    annotations_changed = Signal()
    mouse_position_changed = Signal(int, int, bool)
    label_double_clicked = Signal(int)

    CLASS_COLORS = [
        QColor("#00C853"),
        QColor("#FF1744"),
        QColor("#00B0FF"),
        QColor("#FF9100"),
        QColor("#D500F9"),
        QColor("#00BFA5"),
        QColor("#FFD600"),
        QColor("#7C4DFF"),
        QColor("#64DD17"),
        QColor("#FF6D00"),
        QColor("#1E88E5"),
        QColor("#C2185B"),
        QColor("#00897B"),
        QColor("#5E35B1"),
        QColor("#F4511E"),
        QColor("#3949AB"),
    ]

    HANDLE_SIZE = 12
    MIN_BOX_SIZE = 5
    HIT_MARGIN = 6

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setMinimumSize(600, 500)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setStyleSheet("background-color: #f2f2f2; border: 1px solid #cccccc;")

        self.current_image_path: Optional[Path] = None
        self.original_pixmap: Optional[QPixmap] = None
        self.scaled_pixmap: Optional[QPixmap] = None
        self.image_draw_rect: Optional[QRect] = None

        self.annotations: Dict[str, List[dict]] = {}

        self.class_names: List[str] = []
        self.current_class_id = 0

        self.mode = "draw"

        self.is_drawing = False
        self.start_point = QPoint()
        self.end_point = QPoint()

        self.selected_box_index: Optional[int] = None

        self.is_moving = False
        self.is_resizing = False
        self.active_handle: Optional[str] = None
        self.drag_start_img_point: Optional[QPoint] = None
        self.drag_original_box: Optional[dict] = None
        self.geometry_changed_during_drag = False
        self.history_pushed_for_drag = False

        self.zoom_factor = 1.0
        self.min_zoom = 0.2
        self.max_zoom = 8.0
        self.pan_offset = QPoint(0, 0)

        self.is_panning = False
        self.pan_start_pos = QPoint()
        self.pan_start_offset = QPoint()

        self.undo_stack: Dict[str, List[List[dict]]] = {}
        self.redo_stack: Dict[str, List[List[dict]]] = {}
        self.max_history = 50

        # 十字参考线
        self.show_crosshair = True
        self.crosshair_inside_image = False
        self.crosshair_widget_pos = QPoint()

        self._update_cursor()

    def set_class_names(self, class_names: List[str]):
        self.class_names = class_names or []
        self.update()

    def set_current_class_id(self, class_id: int):
        self.current_class_id = max(0, class_id)

    def set_mode(self, mode: str):
        if mode not in ("draw", "select"):
            return
        self.mode = mode
        if mode == "draw":
            self.selected_box_index = None

        # 模式切换时立即刷新参考线状态
        self._refresh_crosshair_from_global_cursor()

        self._update_cursor()
        self.update()

    def toggle_mode(self):
        if self.mode == "draw":
            self.set_mode("select")
        else:
            self.set_mode("draw")

    def toggle_crosshair(self):
        self.show_crosshair = not self.show_crosshair
        self._refresh_crosshair_from_global_cursor()
        self.update()

    def load_image(self, image_path: Path):
        self.current_image_path = image_path
        self.original_pixmap = QPixmap(str(image_path))
        self.selected_box_index = None
        self.is_drawing = False
        self.is_moving = False
        self.is_resizing = False
        self.active_handle = None
        self.drag_start_img_point = None
        self.drag_original_box = None
        self.geometry_changed_during_drag = False
        self.history_pushed_for_drag = False

        self.zoom_factor = 1.0
        self.pan_offset = QPoint(0, 0)
        self.is_panning = False

        self.crosshair_inside_image = False
        self.crosshair_widget_pos = QPoint()

        if self.original_pixmap.isNull():
            self.original_pixmap = None
            self.scaled_pixmap = None
            self.image_draw_rect = None
            self.update()
            return

        self._update_scaled_pixmap()
        self._refresh_crosshair_from_global_cursor()
        self.update()

    def _normalize_box(self, box: dict) -> dict:
        return {
            "x1": int(box.get("x1", 0)),
            "y1": int(box.get("y1", 0)),
            "x2": int(box.get("x2", 0)),
            "y2": int(box.get("y2", 0)),
            "class_id": int(box.get("class_id", 0)),
            "source": str(box.get("source", "manual") or "manual"),
            "confidence": None if box.get("confidence") is None else float(box.get("confidence")),
        }

    def _get_image_key(self) -> Optional[str]:
        if self.current_image_path is None:
            return None
        return str(self.current_image_path)

    def _snapshot_current_annotations(self) -> list[dict]:
        return deepcopy(self.get_current_annotations())

    def _ensure_history_containers(self) -> None:
        image_key = self._get_image_key()
        if image_key is None:
            return
        self.undo_stack.setdefault(image_key, [])
        self.redo_stack.setdefault(image_key, [])

    def _push_undo_state(self) -> None:
        image_key = self._get_image_key()
        if image_key is None:
            return

        self._ensure_history_containers()
        snapshot = self._snapshot_current_annotations()
        self.undo_stack[image_key].append(snapshot)

        if len(self.undo_stack[image_key]) > self.max_history:
            self.undo_stack[image_key].pop(0)

        self.redo_stack[image_key].clear()

    def undo(self) -> bool:
        image_key = self._get_image_key()
        if image_key is None:
            return False

        self._ensure_history_containers()
        if not self.undo_stack[image_key]:
            return False

        current_snapshot = self._snapshot_current_annotations()
        self.redo_stack[image_key].append(current_snapshot)

        prev_snapshot = self.undo_stack[image_key].pop()
        self.annotations[image_key] = deepcopy(prev_snapshot)
        self.selected_box_index = None
        self.update()
        self.annotations_changed.emit()
        return True

    def redo(self) -> bool:
        image_key = self._get_image_key()
        if image_key is None:
            return False

        self._ensure_history_containers()
        if not self.redo_stack[image_key]:
            return False

        current_snapshot = self._snapshot_current_annotations()
        self.undo_stack[image_key].append(current_snapshot)

        next_snapshot = self.redo_stack[image_key].pop()
        self.annotations[image_key] = deepcopy(next_snapshot)
        self.selected_box_index = None
        self.update()
        self.annotations_changed.emit()
        return True

    def set_selected_box_index(self, index: int | None) -> None:
        boxes = self.get_current_annotations()
        if index is not None:
            if not (0 <= index < len(boxes)):
                index = None
        self.selected_box_index = index
        self.update()

    def select_next_box(self) -> bool:
        boxes = self.get_current_annotations()
        if not boxes:
            return False

        if self.selected_box_index is None:
            self.selected_box_index = 0
        else:
            self.selected_box_index = (self.selected_box_index + 1) % len(boxes)

        self.update()
        return True

    def select_prev_box(self) -> bool:
        boxes = self.get_current_annotations()
        if not boxes:
            return False

        if self.selected_box_index is None:
            self.selected_box_index = len(boxes) - 1
        else:
            self.selected_box_index = (self.selected_box_index - 1) % len(boxes)

        self.update()
        return True

    def copy_annotations_as_manual(self, boxes: List[dict]) -> None:
        if self.current_image_path is None:
            return

        image_key = str(self.current_image_path)
        self._push_undo_state()

        manual_boxes: list[dict] = []
        for box in boxes:
            new_box = dict(box)
            new_box["source"] = "manual"
            new_box["confidence"] = None
            manual_boxes.append(self._normalize_box(new_box))

        self.annotations[image_key] = manual_boxes
        self.selected_box_index = None
        self.update()
        self.annotations_changed.emit()

    def set_current_annotations(self, boxes: List[dict]):
        if self.current_image_path is None:
            return

        image_key = str(self.current_image_path)
        self.annotations[image_key] = [self._normalize_box(box) for box in boxes]
        self.selected_box_index = None
        self._ensure_history_containers()
        self.update()

    def clear_current_annotations(self):
        if self.current_image_path is None:
            return

        image_key = str(self.current_image_path)
        if self.annotations.get(image_key):
            self._push_undo_state()

        self.annotations[image_key] = []
        self.selected_box_index = None
        self.update()
        self.annotations_changed.emit()

    def remove_last_annotation(self):
        if self.current_image_path is None:
            return

        image_key = str(self.current_image_path)
        boxes = self.annotations.get(image_key, [])
        if boxes:
            self._push_undo_state()
            boxes.pop()
            self.selected_box_index = None
            self.update()
            self.annotations_changed.emit()

    def delete_selected_annotation(self):
        if self.current_image_path is None:
            return

        image_key = str(self.current_image_path)
        boxes = self.annotations.get(image_key, [])

        if self.selected_box_index is None:
            return

        if 0 <= self.selected_box_index < len(boxes):
            self._push_undo_state()
            boxes.pop(self.selected_box_index)
            self.selected_box_index = None
            self.update()
            self.annotations_changed.emit()

    def get_current_annotations(self) -> List[dict]:
        if self.current_image_path is None:
            return []

        image_key = str(self.current_image_path)
        return self.annotations.get(image_key, [])

    def set_box_class_id(self, box_index: int, class_id: int):
        if self.current_image_path is None:
            return

        image_key = str(self.current_image_path)
        boxes = self.annotations.get(image_key, [])
        if 0 <= box_index < len(boxes):
            self._push_undo_state()
            boxes[box_index]["class_id"] = int(class_id)
            self.mark_box_as_manual(box_index, emit_signal=False)
            self.selected_box_index = box_index
            self.update()
            self.annotations_changed.emit()

    def set_box_source(self, box_index: int, source: str):
        if self.current_image_path is None:
            return
        image_key = str(self.current_image_path)
        boxes = self.annotations.get(image_key, [])
        if 0 <= box_index < len(boxes):
            boxes[box_index]["source"] = str(source)

    def set_box_confidence(self, box_index: int, confidence: float | None):
        if self.current_image_path is None:
            return
        image_key = str(self.current_image_path)
        boxes = self.annotations.get(image_key, [])
        if 0 <= box_index < len(boxes):
            boxes[box_index]["confidence"] = None if confidence is None else float(confidence)

    def mark_box_as_manual(self, box_index: int, emit_signal: bool = True):
        if self.current_image_path is None:
            return
        image_key = str(self.current_image_path)
        boxes = self.annotations.get(image_key, [])
        if 0 <= box_index < len(boxes):
            boxes[box_index]["source"] = "manual"
            boxes[box_index]["confidence"] = None
            self.update()
            if emit_signal:
                self.annotations_changed.emit()

    def confirm_all_auto_boxes(self, emit_signal: bool = True) -> int:
        if self.current_image_path is None:
            return 0

        image_key = str(self.current_image_path)
        boxes = self.annotations.get(image_key, [])

        changed_count = sum(
            1 for box in boxes
            if str(box.get("source", "manual") or "manual") == "auto"
        )
        if changed_count <= 0:
            return 0

        self._push_undo_state()

        for box in boxes:
            if str(box.get("source", "manual") or "manual") == "auto":
                box["source"] = "manual"
                box["confidence"] = None

        self.update()
        if emit_signal:
            self.annotations_changed.emit()
        return changed_count

    def delete_all_auto_boxes(self, emit_signal: bool = True) -> int:
        if self.current_image_path is None:
            return 0

        image_key = str(self.current_image_path)
        boxes = self.annotations.get(image_key, [])
        auto_count = sum(1 for box in boxes if str(box.get("source", "manual") or "manual") == "auto")

        if auto_count <= 0:
            return 0

        self._push_undo_state()
        self.annotations[image_key] = [
            dict(box) for box in boxes
            if str(box.get("source", "manual") or "manual") != "auto"
        ]
        self.selected_box_index = None
        self.update()

        if emit_signal:
            self.annotations_changed.emit()
        return auto_count

    def nudge_selected_box(self, dx: int, dy: int) -> bool:
        if self.current_image_path is None or self.original_pixmap is None:
            return False

        image_key = str(self.current_image_path)
        boxes = self.annotations.get(image_key, [])

        if self.selected_box_index is None or not (0 <= self.selected_box_index < len(boxes)):
            return False

        self._push_undo_state()

        box = dict(boxes[self.selected_box_index])
        img_w = self.original_pixmap.width()
        img_h = self.original_pixmap.height()

        w = box["x2"] - box["x1"]
        h = box["y2"] - box["y1"]

        new_x1 = box["x1"] + dx
        new_y1 = box["y1"] + dy
        new_x2 = new_x1 + w
        new_y2 = new_y1 + h

        if new_x1 < 0:
            new_x2 -= new_x1
            new_x1 = 0
        if new_y1 < 0:
            new_y2 -= new_y1
            new_y1 = 0
        if new_x2 > img_w - 1:
            diff = new_x2 - (img_w - 1)
            new_x1 -= diff
            new_x2 = img_w - 1
        if new_y2 > img_h - 1:
            diff = new_y2 - (img_h - 1)
            new_y1 -= diff
            new_y2 = img_h - 1

        boxes[self.selected_box_index]["x1"] = int(max(0, new_x1))
        boxes[self.selected_box_index]["y1"] = int(max(0, new_y1))
        boxes[self.selected_box_index]["x2"] = int(min(img_w - 1, new_x2))
        boxes[self.selected_box_index]["y2"] = int(min(img_h - 1, new_y2))
        boxes[self.selected_box_index]["source"] = "manual"
        boxes[self.selected_box_index]["confidence"] = None

        self.update()
        self.annotations_changed.emit()
        return True

    def adjust_selected_box_edge(self, edge: str, delta: int) -> bool:
        if self.current_image_path is None or self.original_pixmap is None:
            return False

        image_key = str(self.current_image_path)
        boxes = self.annotations.get(image_key, [])

        if self.selected_box_index is None or not (0 <= self.selected_box_index < len(boxes)):
            return False

        self._push_undo_state()

        box = boxes[self.selected_box_index]
        img_w = self.original_pixmap.width()
        img_h = self.original_pixmap.height()

        x1 = int(box["x1"])
        y1 = int(box["y1"])
        x2 = int(box["x2"])
        y2 = int(box["y2"])

        if edge == "left":
            x1 += delta
            x1 = max(0, min(x1, x2 - self.MIN_BOX_SIZE))
        elif edge == "right":
            x2 += delta
            x2 = min(img_w - 1, max(x2, x1 + self.MIN_BOX_SIZE))
        elif edge == "top":
            y1 += delta
            y1 = max(0, min(y1, y2 - self.MIN_BOX_SIZE))
        elif edge == "bottom":
            y2 += delta
            y2 = min(img_h - 1, max(y2, y1 + self.MIN_BOX_SIZE))
        else:
            return False

        box["x1"] = x1
        box["y1"] = y1
        box["x2"] = x2
        box["y2"] = y2
        box["source"] = "manual"
        box["confidence"] = None

        self.update()
        self.annotations_changed.emit()
        return True

    def paintEvent(self, event):
        super().paintEvent(event)

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        if self.scaled_pixmap is not None and self.image_draw_rect is not None:
            painter.drawPixmap(self.image_draw_rect, self.scaled_pixmap)

        self._draw_crosshair(painter)
        self._draw_saved_boxes(painter)

        if self.is_drawing and self.current_image_path is not None:
            temp_rect = QRect(self.start_point, self.end_point).normalized()
            color = self._get_color_by_class_id(self.current_class_id)
            pen = QPen(color, 2, Qt.SolidLine)
            painter.setPen(pen)
            painter.drawRect(temp_rect)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_scaled_pixmap()
        self._refresh_crosshair_from_global_cursor()

    def leaveEvent(self, event):
        super().leaveEvent(event)
        self.crosshair_inside_image = False
        self.update()
        self.mouse_position_changed.emit(-1, -1, False)

    def wheelEvent(self, event):
        if self.original_pixmap is None:
            return

        angle = event.angleDelta().y()
        if angle == 0:
            return

        old_zoom = self.zoom_factor
        step = 1.15 if angle > 0 else (1.0 / 1.15)
        new_zoom = max(self.min_zoom, min(self.max_zoom, self.zoom_factor * step))

        if abs(new_zoom - old_zoom) < 1e-6:
            return

        cursor_pos = event.position().toPoint()
        old_image_point = self._widget_point_to_image_point(cursor_pos)

        self.zoom_factor = new_zoom
        self._update_scaled_pixmap()

        if old_image_point is not None and self.image_draw_rect is not None:
            new_widget_point = self._image_point_to_widget_point(old_image_point)
            if new_widget_point is not None:
                delta = cursor_pos - new_widget_point
                self.pan_offset += delta
                self._update_scaled_pixmap()

        self._update_crosshair_state(cursor_pos)
        self.update()

    def mousePressEvent(self, event):
        self.setFocus()

        if self.current_image_path is None:
            return

        if event.button() == Qt.MiddleButton:
            self.is_panning = True
            self.pan_start_pos = event.pos()
            self.pan_start_offset = QPoint(self.pan_offset)
            self.setCursor(QCursor(Qt.ClosedHandCursor))
            self._update_crosshair_state(event.pos())
            return

        if self.image_draw_rect is None:
            return

        if event.button() != Qt.LeftButton:
            return

        self._emit_mouse_position(event.pos())
        self._update_crosshair_state(event.pos())

        if self.mode == "draw":
            if not self.image_draw_rect.contains(event.pos()):
                return

            self.is_drawing = True
            self.start_point = event.pos()
            self.end_point = event.pos()
            self.update()
            return

        image_key = str(self.current_image_path)
        boxes = self.annotations.get(image_key, [])

        if not boxes:
            self.selected_box_index = None
            self.update()
            return

        clicked_index = self._find_box_index_at_widget_pos(event.pos())

        if clicked_index is None:
            self.selected_box_index = None
            self.update()
            return

        self.selected_box_index = clicked_index

        handle_name = self._hit_test_handle(event.pos())
        img_point = self._widget_point_to_image_point(event.pos())
        if img_point is None:
            self.update()
            return

        self.drag_start_img_point = img_point
        self.drag_original_box = dict(boxes[self.selected_box_index])
        self.geometry_changed_during_drag = False
        self.history_pushed_for_drag = False

        if handle_name is not None:
            self.is_resizing = True
            self.active_handle = handle_name
            self.is_moving = False
        else:
            self.is_moving = True
            self.is_resizing = False
            self.active_handle = None

        self.update()

    def mouseDoubleClickEvent(self, event):
        if self.current_image_path is None:
            return

        if event.button() != Qt.LeftButton:
            return

        if self.mode != "select":
            return

        box_index = self._find_box_index_by_label_rect(event.pos())
        if box_index is None:
            return

        self.selected_box_index = box_index
        self.update()
        self.label_double_clicked.emit(box_index)

    def mouseMoveEvent(self, event):
        self._emit_mouse_position(event.pos())
        self._update_crosshair_state(event.pos())

        if self.current_image_path is None:
            return

        if self.is_panning:
            delta = event.pos() - self.pan_start_pos
            self.pan_offset = self.pan_start_offset + delta
            self._update_scaled_pixmap()
            self._update_crosshair_state(event.pos())
            self.update()
            return

        if self.mode == "draw":
            if self.is_drawing:
                self.end_point = self._clamp_point_to_image_rect(event.pos())
            self.update()
            return

        self._update_select_mode_cursor(event.pos())

        image_key = str(self.current_image_path)
        boxes = self.annotations.get(image_key, [])

        if self.selected_box_index is None:
            self.update()
            return
        if not (0 <= self.selected_box_index < len(boxes)):
            self.update()
            return

        current_img_point = self._widget_point_to_image_point(event.pos())
        if current_img_point is None:
            self.update()
            return

        if self.is_moving and self.drag_start_img_point is not None and self.drag_original_box is not None:
            if not self.history_pushed_for_drag:
                self._push_undo_state()
                self.history_pushed_for_drag = True

            dx = current_img_point.x() - self.drag_start_img_point.x()
            dy = current_img_point.y() - self.drag_start_img_point.y()

            new_box = dict(self.drag_original_box)
            w = new_box["x2"] - new_box["x1"]
            h = new_box["y2"] - new_box["y1"]

            new_x1 = new_box["x1"] + dx
            new_y1 = new_box["y1"] + dy
            new_x2 = new_x1 + w
            new_y2 = new_y1 + h

            img_w = self.original_pixmap.width()
            img_h = self.original_pixmap.height()

            if new_x1 < 0:
                new_x2 -= new_x1
                new_x1 = 0
            if new_y1 < 0:
                new_y2 -= new_y1
                new_y1 = 0
            if new_x2 > img_w - 1:
                diff = new_x2 - (img_w - 1)
                new_x1 -= diff
                new_x2 = img_w - 1
            if new_y2 > img_h - 1:
                diff = new_y2 - (img_h - 1)
                new_y1 -= diff
                new_y2 = img_h - 1

            boxes[self.selected_box_index]["x1"] = int(max(0, new_x1))
            boxes[self.selected_box_index]["y1"] = int(max(0, new_y1))
            boxes[self.selected_box_index]["x2"] = int(min(img_w - 1, new_x2))
            boxes[self.selected_box_index]["y2"] = int(min(img_h - 1, new_y2))
            self.geometry_changed_during_drag = True
            self.update()
            return

        if self.is_resizing and self.drag_original_box is not None and self.active_handle is not None:
            if not self.history_pushed_for_drag:
                self._push_undo_state()
                self.history_pushed_for_drag = True

            box = self._resize_box(self.drag_original_box, current_img_point, self.active_handle)
            boxes[self.selected_box_index]["x1"] = box["x1"]
            boxes[self.selected_box_index]["y1"] = box["y1"]
            boxes[self.selected_box_index]["x2"] = box["x2"]
            boxes[self.selected_box_index]["y2"] = box["y2"]
            boxes[self.selected_box_index]["class_id"] = box["class_id"]
            boxes[self.selected_box_index]["source"] = box["source"]
            boxes[self.selected_box_index]["confidence"] = box["confidence"]
            self.geometry_changed_during_drag = True
            self.update()
            return

        self.update()

    def mouseReleaseEvent(self, event):
        if self.current_image_path is None:
            return

        if event.button() == Qt.MiddleButton:
            self.is_panning = False
            self._update_cursor()
            self._update_crosshair_state(event.pos())
            return

        self._emit_mouse_position(event.pos())
        self._update_crosshair_state(event.pos())

        if event.button() != Qt.LeftButton:
            return

        if self.mode == "draw":
            if not self.is_drawing:
                return

            self.is_drawing = False
            self.end_point = self._clamp_point_to_image_rect(event.pos())

            draw_rect = QRect(self.start_point, self.end_point).normalized()

            if draw_rect.width() < self.MIN_BOX_SIZE or draw_rect.height() < self.MIN_BOX_SIZE:
                self.update()
                return

            image_box = self._widget_rect_to_image_rect(draw_rect)
            if image_box is not None:
                image_key = str(self.current_image_path)
                if image_key not in self.annotations:
                    self.annotations[image_key] = []

                self._push_undo_state()

                image_box["class_id"] = self.current_class_id
                image_box["source"] = "manual"
                image_box["confidence"] = None
                self.annotations[image_key].append(image_box)
                self.selected_box_index = None

            self.update()
            self.annotations_changed.emit()
            return

        changed = self.geometry_changed_during_drag

        if changed and self.selected_box_index is not None:
            self.mark_box_as_manual(self.selected_box_index, emit_signal=False)

        self.is_moving = False
        self.is_resizing = False
        self.active_handle = None
        self.drag_start_img_point = None
        self.drag_original_box = None
        self.geometry_changed_during_drag = False
        self.history_pushed_for_drag = False

        self.update()

        if changed:
            self.annotations_changed.emit()

    def _update_scaled_pixmap(self):
        if self.original_pixmap is None:
            self.scaled_pixmap = None
            self.image_draw_rect = None
            return

        base_w = max(1, self.width())
        base_h = max(1, self.height())

        fit_scale = min(
            base_w / max(1, self.original_pixmap.width()),
            base_h / max(1, self.original_pixmap.height())
        )
        scaled_w = max(1, int(self.original_pixmap.width() * fit_scale * self.zoom_factor))
        scaled_h = max(1, int(self.original_pixmap.height() * fit_scale * self.zoom_factor))

        self.scaled_pixmap = self.original_pixmap.scaled(
            scaled_w,
            scaled_h,
            Qt.IgnoreAspectRatio,
            Qt.SmoothTransformation
        )

        x = (base_w - scaled_w) // 2 + self.pan_offset.x()
        y = (base_h - scaled_h) // 2 + self.pan_offset.y()
        self.image_draw_rect = QRect(x, y, scaled_w, scaled_h)

    def _should_show_crosshair(self) -> bool:
        return self.show_crosshair and self.mode == "draw"

    def _draw_crosshair(self, painter: QPainter):
        if not self._should_show_crosshair():
            return
        if not self.crosshair_inside_image:
            return
        if self.image_draw_rect is None:
            return

        x = min(max(self.crosshair_widget_pos.x(), self.image_draw_rect.left()), self.image_draw_rect.right())
        y = min(max(self.crosshair_widget_pos.y(), self.image_draw_rect.top()), self.image_draw_rect.bottom())

        pen = QPen(QColor(0, 255, 255, 180), 1, Qt.DashLine)
        painter.setPen(pen)

        painter.drawLine(self.image_draw_rect.left(), y, self.image_draw_rect.right(), y)
        painter.drawLine(x, self.image_draw_rect.top(), x, self.image_draw_rect.bottom())

    def _draw_saved_boxes(self, painter: QPainter):
        if self.current_image_path is None:
            return

        if self.original_pixmap is None or self.image_draw_rect is None:
            return

        image_key = str(self.current_image_path)
        boxes = self.annotations.get(image_key, [])

        font = QFont()
        font.setPointSize(10)
        painter.setFont(font)

        for idx, box in enumerate(boxes):
            class_id = int(box.get("class_id", 0))
            color = self._get_color_by_class_id(class_id)
            draw_rect = self._image_rect_to_widget_rect(box)
            if draw_rect is None:
                continue

            source = str(box.get("source", "manual") or "manual")
            pen_style = Qt.DashLine if source == "auto" else Qt.SolidLine
            pen_width = 3 if idx == self.selected_box_index else 2
            pen = QPen(color, pen_width, pen_style)
            painter.setPen(pen)
            painter.drawRect(draw_rect)

            label_text = self._get_display_label(box)
            label_rect = self._get_label_rect(draw_rect, label_text)
            painter.fillRect(label_rect, color)
            painter.setPen(Qt.black)
            painter.drawText(label_rect, Qt.AlignCenter, label_text)

            if idx == self.selected_box_index and self.mode == "select":
                self._draw_resize_handles(painter, draw_rect, color)

    def _draw_resize_handles(self, painter: QPainter, rect: QRect, color: QColor):
        handles = self._get_handle_rects(rect)
        painter.setPen(QPen(Qt.black, 1))
        for handle_rect in handles.values():
            painter.fillRect(handle_rect, color)
            painter.drawRect(handle_rect)

    def _get_class_name(self, class_id: int) -> str:
        if 0 <= class_id < len(self.class_names):
            return self.class_names[class_id]
        return f"cls_{class_id}"

    def _get_display_label(self, box: dict) -> str:
        class_name = self._get_class_name(int(box.get("class_id", 0)))
        source = str(box.get("source", "manual") or "manual")
        tag = "[A]" if source == "auto" else "[M]"
        return f"{class_name} {tag}"

    def _get_color_by_class_id(self, class_id: int) -> QColor:
        return self.CLASS_COLORS[class_id % len(self.CLASS_COLORS)]

    def _get_label_rect(self, draw_rect: QRect, label_text: str) -> QRect:
        text_width = max(80, min(180, 9 * len(label_text) + 20))
        return QRect(draw_rect.left(), max(0, draw_rect.top() - 22), text_width, 20)

    def _find_box_index_by_label_rect(self, pos: QPoint) -> Optional[int]:
        if self.current_image_path is None:
            return None

        boxes = self.get_current_annotations()
        for idx in range(len(boxes) - 1, -1, -1):
            box = boxes[idx]
            draw_rect = self._image_rect_to_widget_rect(box)
            if draw_rect is None:
                continue
            label_rect = self._get_label_rect(draw_rect, self._get_display_label(box))
            if label_rect.contains(pos):
                return idx
        return None

    def _widget_rect_to_image_rect(self, rect: QRect) -> Optional[dict]:
        if self.original_pixmap is None or self.image_draw_rect is None:
            return None

        img_w = self.original_pixmap.width()
        img_h = self.original_pixmap.height()
        draw_w = self.image_draw_rect.width()
        draw_h = self.image_draw_rect.height()

        if draw_w <= 0 or draw_h <= 0:
            return None

        x1 = rect.left() - self.image_draw_rect.left()
        y1 = rect.top() - self.image_draw_rect.top()
        x2 = rect.right() - self.image_draw_rect.left()
        y2 = rect.bottom() - self.image_draw_rect.top()

        x1 = max(0, min(x1, draw_w))
        y1 = max(0, min(y1, draw_h))
        x2 = max(0, min(x2, draw_w))
        y2 = max(0, min(y2, draw_h))

        img_x1 = int(x1 * img_w / draw_w)
        img_y1 = int(y1 * img_h / draw_h)
        img_x2 = int(x2 * img_w / draw_w)
        img_y2 = int(y2 * img_h / draw_h)

        return {
            "x1": min(img_x1, img_x2),
            "y1": min(img_y1, img_y2),
            "x2": max(img_x1, img_x2),
            "y2": max(img_y1, img_y2),
        }

    def _image_rect_to_widget_rect(self, box: dict) -> Optional[QRect]:
        if self.original_pixmap is None or self.image_draw_rect is None:
            return None

        img_w = self.original_pixmap.width()
        img_h = self.original_pixmap.height()
        draw_w = self.image_draw_rect.width()
        draw_h = self.image_draw_rect.height()

        if img_w <= 0 or img_h <= 0:
            return None

        x1 = int(box["x1"] * draw_w / img_w) + self.image_draw_rect.left()
        y1 = int(box["y1"] * draw_h / img_h) + self.image_draw_rect.top()
        x2 = int(box["x2"] * draw_w / img_w) + self.image_draw_rect.left()
        y2 = int(box["y2"] * draw_h / img_h) + self.image_draw_rect.top()

        return QRect(QPoint(x1, y1), QPoint(x2, y2)).normalized()

    def _widget_point_to_image_point(self, point: QPoint) -> Optional[QPoint]:
        if self.original_pixmap is None or self.image_draw_rect is None:
            return None

        if not self.image_draw_rect.contains(point):
            return None

        img_w = self.original_pixmap.width()
        img_h = self.original_pixmap.height()
        draw_w = self.image_draw_rect.width()
        draw_h = self.image_draw_rect.height()

        px = point.x() - self.image_draw_rect.left()
        py = point.y() - self.image_draw_rect.top()

        px = max(0, min(px, draw_w))
        py = max(0, min(py, draw_h))

        img_x = int(px * img_w / draw_w)
        img_y = int(py * img_h / draw_h)

        img_x = max(0, min(img_x, img_w - 1))
        img_y = max(0, min(img_y, img_h - 1))

        return QPoint(img_x, img_y)

    def _image_point_to_widget_point(self, point: QPoint) -> Optional[QPoint]:
        if self.original_pixmap is None or self.image_draw_rect is None:
            return None

        img_w = self.original_pixmap.width()
        img_h = self.original_pixmap.height()
        draw_w = self.image_draw_rect.width()
        draw_h = self.image_draw_rect.height()

        if img_w <= 0 or img_h <= 0:
            return None

        x = int(point.x() * draw_w / img_w) + self.image_draw_rect.left()
        y = int(point.y() * draw_h / img_h) + self.image_draw_rect.top()
        return QPoint(x, y)

    def _clamp_point_to_image_rect(self, point: QPoint) -> QPoint:
        if self.image_draw_rect is None:
            return point

        x = min(max(point.x(), self.image_draw_rect.left()), self.image_draw_rect.right())
        y = min(max(point.y(), self.image_draw_rect.top()), self.image_draw_rect.bottom())
        return QPoint(x, y)

    def _find_box_index_at_widget_pos(self, pos: QPoint) -> Optional[int]:
        if self.current_image_path is None:
            return None

        boxes = self.get_current_annotations()

        for idx in range(len(boxes) - 1, -1, -1):
            rect = self._image_rect_to_widget_rect(boxes[idx])
            if rect is not None and rect.adjusted(-self.HIT_MARGIN, -self.HIT_MARGIN, self.HIT_MARGIN, self.HIT_MARGIN).contains(pos):
                return idx

        return None

    def _get_handle_rects(self, rect: QRect) -> Dict[str, QRect]:
        s = self.HANDLE_SIZE
        cx = rect.center().x()
        cy = rect.center().y()

        return {
            "tl": QRect(rect.left() - s // 2, rect.top() - s // 2, s, s),
            "tm": QRect(cx - s // 2, rect.top() - s // 2, s, s),
            "tr": QRect(rect.right() - s // 2, rect.top() - s // 2, s, s),
            "ml": QRect(rect.left() - s // 2, cy - s // 2, s, s),
            "mr": QRect(rect.right() - s // 2, cy - s // 2, s, s),
            "bl": QRect(rect.left() - s // 2, rect.bottom() - s // 2, s, s),
            "bm": QRect(cx - s // 2, rect.bottom() - s // 2, s, s),
            "br": QRect(rect.right() - s // 2, rect.bottom() - s // 2, s, s),
        }

    def _hit_test_handle(self, pos: QPoint) -> Optional[str]:
        if self.selected_box_index is None:
            return None

        boxes = self.get_current_annotations()
        if not (0 <= self.selected_box_index < len(boxes)):
            return None

        rect = self._image_rect_to_widget_rect(boxes[self.selected_box_index])
        if rect is None:
            return None

        handles = self._get_handle_rects(rect)
        for name, handle_rect in handles.items():
            if handle_rect.adjusted(-2, -2, 2, 2).contains(pos):
                return name

        return None

    def _resize_box(self, original_box: dict, current_img_point: QPoint, handle: str) -> dict:
        img_w = self.original_pixmap.width()
        img_h = self.original_pixmap.height()

        x1 = original_box["x1"]
        y1 = original_box["y1"]
        x2 = original_box["x2"]
        y2 = original_box["y2"]

        px = max(0, min(current_img_point.x(), img_w - 1))
        py = max(0, min(current_img_point.y(), img_h - 1))

        if "l" in handle:
            x1 = px
        if "r" in handle:
            x2 = px
        if handle in ("tm", "tl", "tr"):
            y1 = py
        if handle in ("bm", "bl", "br"):
            y2 = py

        if handle == "ml":
            x1 = px
        if handle == "mr":
            x2 = px

        if abs(x2 - x1) < self.MIN_BOX_SIZE:
            if "l" in handle:
                x1 = x2 - self.MIN_BOX_SIZE
            else:
                x2 = x1 + self.MIN_BOX_SIZE

        if abs(y2 - y1) < self.MIN_BOX_SIZE:
            if handle in ("tm", "tl", "tr"):
                y1 = y2 - self.MIN_BOX_SIZE
            else:
                y2 = y1 + self.MIN_BOX_SIZE

        x1 = max(0, min(x1, img_w - 1))
        x2 = max(0, min(x2, img_w - 1))
        y1 = max(0, min(y1, img_h - 1))
        y2 = max(0, min(y2, img_h - 1))

        return {
            "x1": min(x1, x2),
            "y1": min(y1, y2),
            "x2": max(x1, x2),
            "y2": max(y1, y2),
            "class_id": int(original_box.get("class_id", 0)),
            "source": str(original_box.get("source", "manual") or "manual"),
            "confidence": None if original_box.get("confidence") is None else float(original_box.get("confidence")),
        }

    def _emit_mouse_position(self, widget_pos: QPoint):
        img_point = self._widget_point_to_image_point(widget_pos)
        if img_point is None:
            self.mouse_position_changed.emit(-1, -1, False)
        else:
            self.mouse_position_changed.emit(img_point.x(), img_point.y(), True)

    def _update_crosshair_state(self, widget_pos: QPoint):
        self.crosshair_widget_pos = widget_pos
        self.crosshair_inside_image = bool(
            self._should_show_crosshair()
            and self.image_draw_rect is not None
            and self.image_draw_rect.contains(widget_pos)
        )

    def _refresh_crosshair_from_global_cursor(self):
        if self.image_draw_rect is None:
            self.crosshair_inside_image = False
            return

        local_pos = self.mapFromGlobal(QCursor.pos())
        self._update_crosshair_state(local_pos)

    def _update_cursor(self):
        if self.is_panning:
            self.setCursor(Qt.ClosedHandCursor)
            return

        if self.mode == "draw":
            self.setCursor(Qt.CrossCursor)
        else:
            self.setCursor(Qt.ArrowCursor)

    def _update_select_mode_cursor(self, pos: QPoint):
        if self.mode != "select" or self.is_panning:
            return

        handle = self._hit_test_handle(pos)
        if handle in ("tl", "br"):
            self.setCursor(QCursor(Qt.SizeFDiagCursor))
            return
        if handle in ("tr", "bl"):
            self.setCursor(QCursor(Qt.SizeBDiagCursor))
            return
        if handle in ("ml", "mr"):
            self.setCursor(QCursor(Qt.SizeHorCursor))
            return
        if handle in ("tm", "bm"):
            self.setCursor(QCursor(Qt.SizeVerCursor))
            return

        idx = self._find_box_index_at_widget_pos(pos)
        if idx is not None:
            self.setCursor(QCursor(Qt.SizeAllCursor))
        else:
            self.setCursor(QCursor(Qt.ArrowCursor))

    def focusNextPrevChild(self, next: bool) -> bool:
        return False

    def keyPressEvent(self, event: QKeyEvent):
        if event.key() == Qt.Key_C and not (event.modifiers() & (Qt.ControlModifier | Qt.AltModifier)):
            self.toggle_crosshair()
            event.accept()
            return

        if self.mode == "select":
            ctrl_pressed = bool(event.modifiers() & Qt.ControlModifier)
            alt_pressed = bool(event.modifiers() & Qt.AltModifier)
            step = 10 if ctrl_pressed else 1

            if event.key() == Qt.Key_Tab and not (event.modifiers() & Qt.ShiftModifier):
                if self.select_next_box():
                    event.accept()
                    return

            if event.key() == Qt.Key_Backtab or (
                event.key() == Qt.Key_Tab and (event.modifiers() & Qt.ShiftModifier)
            ):
                if self.select_prev_box():
                    event.accept()
                    return

            if self.selected_box_index is not None:
                if event.key() == Qt.Key_Left:
                    if self.nudge_selected_box(-step, 0):
                        event.accept()
                        return
                elif event.key() == Qt.Key_Right:
                    if self.nudge_selected_box(step, 0):
                        event.accept()
                        return
                elif event.key() == Qt.Key_Up:
                    if self.nudge_selected_box(0, -step):
                        event.accept()
                        return
                elif event.key() == Qt.Key_Down:
                    if self.nudge_selected_box(0, step):
                        event.accept()
                        return
                elif event.key() == Qt.Key_J:
                    delta = step if alt_pressed else -step
                    if self.adjust_selected_box_edge("left", delta):
                        event.accept()
                        return
                elif event.key() == Qt.Key_L:
                    delta = -step if alt_pressed else step
                    if self.adjust_selected_box_edge("right", delta):
                        event.accept()
                        return
                elif event.key() == Qt.Key_I:
                    delta = step if alt_pressed else -step
                    if self.adjust_selected_box_edge("top", delta):
                        event.accept()
                        return
                elif event.key() == Qt.Key_K:
                    delta = -step if alt_pressed else step
                    if self.adjust_selected_box_edge("bottom", delta):
                        event.accept()
                        return

        super().keyPressEvent(event)