from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal


class BatchReviewWorker(QObject):
    """
    后台执行“一键全部审核”。

    设计原则：
    1. 只修改 labels_meta/*.json 中的 source/confidence；
    2. 不重新读取图片尺寸；
    3. 不重写 YOLO txt 坐标；
    4. 不在循环中刷新界面，完成后由主窗口统一刷新。
    """

    progress = Signal(int, int, str)
    log = Signal(str)
    error = Signal(str)
    finished = Signal(dict)

    def __init__(
        self,
        image_names: list[str],
        labels_meta_dir: str | Path,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.image_names = [str(x) for x in image_names]
        self.labels_meta_dir = Path(labels_meta_dir)
        self._is_cancelled = False

    def cancel(self) -> None:
        self._is_cancelled = True

    def _review_one_meta(self, meta_path: Path) -> tuple[bool, int]:
        """
        返回：
        - changed: 当前图片是否发生修改
        - changed_box_count: 修改的框数量
        """
        if not meta_path.exists():
            return False, 0

        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                data = json.load(f) or {}
        except Exception:
            # meta 文件损坏时，不让整个批量审核中断
            return False, 0

        if not isinstance(data, dict):
            return False, 0

        boxes = data.get("boxes")
        if not isinstance(boxes, list):
            return False, 0

        changed = False
        changed_box_count = 0

        for box in boxes:
            if not isinstance(box, dict):
                continue
            source = str(box.get("source", "manual") or "manual").strip().lower()
            if source == "auto":
                box["source"] = "manual"
                box["confidence"] = None
                changed = True
                changed_box_count += 1

        if changed:
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

        return changed, changed_box_count

    def run(self) -> None:
        total = len(self.image_names)
        reviewed_image_count = 0
        reviewed_box_count = 0
        changed_names: list[str] = []
        error_count = 0

        try:
            self.log.emit("开始执行一键全部审核...")
            self.log.emit(f"待扫描图片数: {total}")
            self.log.emit(f"labels_meta_dir: {self.labels_meta_dir}")

            if total <= 0:
                self.finished.emit(
                    {
                        "ok": True,
                        "cancelled": False,
                        "total": 0,
                        "reviewed_image_count": 0,
                        "reviewed_box_count": 0,
                        "changed_names": [],
                        "error_count": 0,
                        "message": "当前项目没有图片",
                    }
                )
                return

            for idx, image_name in enumerate(self.image_names, start=1):
                if self._is_cancelled:
                    self.finished.emit(
                        {
                            "ok": False,
                            "cancelled": True,
                            "total": total,
                            "reviewed_image_count": reviewed_image_count,
                            "reviewed_box_count": reviewed_box_count,
                            "changed_names": changed_names,
                            "error_count": error_count,
                            "message": "一键全部审核已取消",
                        }
                    )
                    return

                stem = Path(image_name).stem
                meta_path = self.labels_meta_dir / f"{stem}.json"
                self.progress.emit(idx, total, image_name)

                try:
                    changed, changed_box_count = self._review_one_meta(meta_path)
                except Exception as e:
                    error_count += 1
                    self.log.emit(f"[WARN] {image_name}: {e}")
                    continue

                if changed:
                    reviewed_image_count += 1
                    reviewed_box_count += changed_box_count
                    changed_names.append(image_name)

            self.finished.emit(
                {
                    "ok": True,
                    "cancelled": False,
                    "total": total,
                    "reviewed_image_count": reviewed_image_count,
                    "reviewed_box_count": reviewed_box_count,
                    "changed_names": changed_names,
                    "error_count": error_count,
                    "message": "一键全部审核完成",
                }
            )

        except Exception as e:
            self.error.emit(str(e))
            self.finished.emit(
                {
                    "ok": False,
                    "cancelled": False,
                    "total": total,
                    "reviewed_image_count": reviewed_image_count,
                    "reviewed_box_count": reviewed_box_count,
                    "changed_names": changed_names,
                    "error_count": error_count + 1,
                    "message": f"{e}\n\n{traceback.format_exc()}",
                }
            )
