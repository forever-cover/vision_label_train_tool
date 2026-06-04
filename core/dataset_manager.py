from pathlib import Path
from typing import Any

import random
import shutil

from PySide6.QtGui import QPixmap

from core.label_meta import load_meta, merge_boxes_with_meta, save_meta
from utils.yolo_io import load_yolo_txt, save_yolo_txt
from utils.yaml_io import load_yaml, save_yaml


class DatasetManager:
    """
    负责：
    1. 导入图片到项目 images 目录
    2. 扫描项目图片列表
    3. 提供图片路径查询
    4. 读写 YOLO 标签文件
    5. 判断图片标注状态
    6. 导出 YOLO 训练数据集结构 + dataset.yaml
    7. 读写 labels_meta 元数据（source/confidence）
    8. 导出时保证图片和标签严格一一对应
    9. 支持导出：
       - Ultralytics 训练包
       - Legacy YOLOv5 训练包
       - 或同时导出两种
    10. 支持导入现有 YOLO 数据集
    11. 支持导入前对 YOLO 数据集结构做探测
    """

    SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    EXPORT_TARGET_ULTRA = "ultralytics_only"
    EXPORT_TARGET_LEGACY = "legacy_yolov5_only"
    EXPORT_TARGET_BOTH = "both"

    def __init__(self, project_data: dict[str, Any]) -> None:
        self.project_data = project_data
        self.project_root = Path(project_data["project_root"])
        self.images_dir = self.project_root / project_data["images_dir"]
        self.labels_dir = self.project_root / project_data["labels_dir"]
        self.labels_meta_dir = self.project_root / project_data.get("labels_meta_dir", "labels_meta")
        self.exports_dir = self.project_root / project_data.get("exports_dir", "exports")
        self.labels_meta_dir.mkdir(parents=True, exist_ok=True)

    def import_images(self, file_paths: list[str]) -> list[str]:
        if not self.images_dir.exists():
            raise FileNotFoundError("项目图片目录不存在: {}".format(self.images_dir))

        imported_names: list[str] = []

        for file_path in file_paths:
            src_path = Path(file_path)

            if not src_path.exists():
                continue

            if src_path.suffix.lower() not in self.SUPPORTED_IMAGE_SUFFIXES:
                continue

            dst_path = self.images_dir / src_path.name

            if dst_path.exists():
                dst_path = self._generate_non_duplicate_path(dst_path)

            shutil.copy2(src_path, dst_path)
            imported_names.append(dst_path.name)

        return imported_names

    def list_images(self) -> list[str]:
        if not self.images_dir.exists():
            return []

        image_names: list[str] = []
        for path in self.images_dir.iterdir():
            if path.is_file() and path.suffix.lower() in self.SUPPORTED_IMAGE_SUFFIXES:
                image_names.append(path.name)

        image_names.sort()
        return image_names

    def get_image_path(self, image_name: str) -> Path:
        return self.images_dir / image_name

    def get_label_path(self, image_name: str) -> Path:
        image_path = Path(image_name)
        return self.labels_dir / f"{image_path.stem}.txt"

    def get_label_meta_path(self, image_name: str) -> Path:
        image_path = Path(image_name)
        return self.labels_meta_dir / f"{image_path.stem}.json"

    def has_annotation(self, image_name: str) -> bool:
        label_path = self.get_label_path(image_name)
        if not label_path.exists():
            return False
        return label_path.stat().st_size > 0

    def save_image_annotations(self, image_name: str, boxes: list[dict[str, Any]]) -> None:
        image_path = self.get_image_path(image_name)
        if not image_path.exists():
            raise FileNotFoundError("图片不存在: {}".format(image_path))

        pixmap = QPixmap(str(image_path))
        if pixmap.isNull():
            raise ValueError("无法读取图片尺寸: {}".format(image_path))

        image_width = pixmap.width()
        image_height = pixmap.height()

        label_path = self.get_label_path(image_name)
        save_yolo_txt(label_path, boxes, image_width, image_height)

        meta_path = self.get_label_meta_path(image_name)
        save_meta(meta_path, boxes)

    def load_image_annotations(self, image_name: str) -> list[dict[str, Any]]:
        image_path = self.get_image_path(image_name)
        if not image_path.exists():
            return []

        pixmap = QPixmap(str(image_path))
        if pixmap.isNull():
            return []

        image_width = pixmap.width()
        image_height = pixmap.height()

        label_path = self.get_label_path(image_name)
        boxes = load_yolo_txt(label_path, image_width, image_height)

        meta_path = self.get_label_meta_path(image_name)
        meta = load_meta(meta_path)
        return merge_boxes_with_meta(boxes, meta)

    def has_auto_annotation(self, image_name: str) -> bool:
        """
        轻量判断图片是否包含 auto 预标注框。

        重要优化：
        1. 这里只读取 labels_meta/*.json，不再调用 load_image_annotations()；
        2. 不读取图片尺寸，不创建 QPixmap，不解析 YOLO 坐标；
        3. 用于左侧图片列表状态刷新和项目统计，避免打开大项目时卡顿。

        状态判断原则：
        - 有标签 txt，且 meta 中存在 source=auto：已预标注；
        - 有标签 txt，但 meta 不存在/损坏/没有 auto：默认已人工完成；
        - 没有标签 txt 或标签为空：未标注。
        """
        if not self.has_annotation(image_name):
            return False

        meta_path = self.get_label_meta_path(image_name)
        if not meta_path.exists():
            return False

        meta = load_meta(meta_path)
        meta_boxes = meta.get("boxes") or []

        for item in meta_boxes:
            if not isinstance(item, dict):
                continue
            source = str(item.get("source", "manual") or "manual").strip().lower()
            if source == "auto":
                return True

        return False

    def is_manually_completed(self, image_name: str) -> bool:
        """
        轻量判断图片是否已人工完成。

        不读取图片尺寸，不解析完整标注，只用于列表状态：
        1. labels/xxx.txt 存在且非空；
        2. labels_meta/xxx.json 中不存在 source=auto。

        兼容老项目：
        - 如果旧项目只有 labels/xxx.txt，没有 labels_meta/xxx.json，默认认为已人工完成。
        """
        if not self.has_annotation(image_name):
            return False
        return not self.has_auto_annotation(image_name)

    def get_image_annotation_status(self, image_name: str) -> str:
        """
        轻量返回图片标注状态：
        - unlabeled   : 未标注
        - prelabeled  : 已预标注（labels_meta 中存在 auto 框，待人工复核）
        - completed   : 已人工完成（有标签且无 auto 框）

        该函数用于打开项目、刷新图片列表、项目统计。
        不会读取图片尺寸，不会加载 QPixmap，不会解析 YOLO 坐标，
        因此不会影响真正打开图片后的标注显示。
        """
        if not self.has_annotation(image_name):
            return "unlabeled"

        if self.has_auto_annotation(image_name):
            return "prelabeled"

        return "completed"

    def get_image_size(self, image_name: str) -> tuple[int, int] | None:
        image_path = self.get_image_path(image_name)
        if not image_path.exists():
            return None

        pixmap = QPixmap(str(image_path))
        if pixmap.isNull():
            return None

        return pixmap.width(), pixmap.height()

    def inspect_yolo_dataset(self, dataset_root: str) -> dict[str, Any]:
        dataset_root_path = Path(dataset_root).resolve()
        if not dataset_root_path.exists():
            raise FileNotFoundError(f"外部数据集根目录不存在: {dataset_root_path}")
        if not dataset_root_path.is_dir():
            raise ValueError(f"外部数据集根目录不是文件夹: {dataset_root_path}")

        layout_info = self._detect_yolo_dataset_layout(dataset_root_path)
        layout_type = layout_info["layout_type"]

        dataset_yaml_path = layout_info.get("dataset_yaml_path")
        class_names = self._load_yolo_dataset_classes(dataset_yaml_path)

        result = {
            "ok": True,
            "dataset_root": str(dataset_root_path),
            "layout_type": layout_type,
            "dataset_yaml_path": str(dataset_yaml_path) if dataset_yaml_path else "",
            "has_dataset_yaml": bool(dataset_yaml_path and Path(dataset_yaml_path).exists()),
            "class_names": class_names,
            "class_count": len(class_names),
            "has_train": False,
            "has_val": False,
            "train_image_count": 0,
            "val_image_count": 0,
            "flat_image_count": 0,
        }

        if layout_type == "split":
            images_train_dir = layout_info.get("images_train_dir")
            labels_train_dir = layout_info.get("labels_train_dir")
            images_val_dir = layout_info.get("images_val_dir")
            labels_val_dir = layout_info.get("labels_val_dir")

            if images_train_dir and labels_train_dir:
                train_info = self._collect_yolo_pairs(images_train_dir, labels_train_dir)
                result["has_train"] = True
                result["train_image_count"] = len(train_info["image_paths"])

            if images_val_dir and labels_val_dir:
                val_info = self._collect_yolo_pairs(images_val_dir, labels_val_dir)
                result["has_val"] = True
                result["val_image_count"] = len(val_info["image_paths"])

        elif layout_type == "flat":
            images_dir = layout_info.get("images_dir")
            labels_dir = layout_info.get("labels_dir")
            flat_info = self._collect_yolo_pairs(images_dir, labels_dir)
            result["flat_image_count"] = len(flat_info["image_paths"])

        return result

    def import_existing_yolo_dataset(
        self,
        dataset_root: str,
        import_train: bool = True,
        import_val: bool = True,
        overwrite_class_names: bool = False,
        progress_callback=None,
    ) -> dict[str, Any]:
        dataset_root_path = Path(dataset_root).resolve()
        if not dataset_root_path.exists():
            raise FileNotFoundError(f"外部数据集根目录不存在: {dataset_root_path}")
        if not dataset_root_path.is_dir():
            raise ValueError(f"外部数据集根目录不是文件夹: {dataset_root_path}")

        layout_info = self._detect_yolo_dataset_layout(dataset_root_path)
        layout_type = layout_info["layout_type"]

        dataset_yaml_path = layout_info.get("dataset_yaml_path")
        class_names = self._load_yolo_dataset_classes(dataset_yaml_path)

        imported_count = 0
        renamed_count = 0
        missing_label_count = 0
        missing_image_count = 0
        imported_names: list[str] = []

        total_candidates = 0
        if layout_type == "split":
            if import_train:
                train_pairs = self._collect_yolo_pairs(
                    layout_info.get("images_train_dir"),
                    layout_info.get("labels_train_dir"),
                )
                total_candidates += len(train_pairs["matched_pairs"])

            if import_val:
                val_pairs = self._collect_yolo_pairs(
                    layout_info.get("images_val_dir"),
                    layout_info.get("labels_val_dir"),
                )
                total_candidates += len(val_pairs["matched_pairs"])

        elif layout_type == "flat":
            flat_pairs = self._collect_yolo_pairs(
                layout_info.get("images_dir"),
                layout_info.get("labels_dir"),
            )
            total_candidates += len(flat_pairs["matched_pairs"])

        progress_state = {
            "current": 0,
            "total": total_candidates,
        }

        if progress_callback is not None:
            progress_callback(0, total_candidates, "开始导入...")

        if layout_type == "split":
            if import_train:
                if progress_callback is not None:
                    progress_callback(progress_state["current"], progress_state["total"], "正在导入 train 集...")

                train_result = self._import_yolo_pairs_to_project(
                    images_dir=layout_info.get("images_train_dir"),
                    labels_dir=layout_info.get("labels_train_dir"),
                    progress_callback=progress_callback,
                    progress_state=progress_state,
                )
                imported_count += train_result["imported_count"]
                renamed_count += train_result["renamed_count"]
                missing_label_count += train_result["missing_label_count"]
                missing_image_count += train_result["missing_image_count"]
                imported_names.extend(train_result["imported_names"])

            if import_val:
                if progress_callback is not None:
                    progress_callback(progress_state["current"], progress_state["total"], "正在导入 val 集...")

                val_result = self._import_yolo_pairs_to_project(
                    images_dir=layout_info.get("images_val_dir"),
                    labels_dir=layout_info.get("labels_val_dir"),
                    progress_callback=progress_callback,
                    progress_state=progress_state,
                )
                imported_count += val_result["imported_count"]
                renamed_count += val_result["renamed_count"]
                missing_label_count += val_result["missing_label_count"]
                missing_image_count += val_result["missing_image_count"]
                imported_names.extend(val_result["imported_names"])

        elif layout_type == "flat":
            if progress_callback is not None:
                progress_callback(progress_state["current"], progress_state["total"], "正在导入平铺数据集...")

            flat_result = self._import_yolo_pairs_to_project(
                images_dir=layout_info.get("images_dir"),
                labels_dir=layout_info.get("labels_dir"),
                progress_callback=progress_callback,
                progress_state=progress_state,
            )
            imported_count += flat_result["imported_count"]
            renamed_count += flat_result["renamed_count"]
            missing_label_count += flat_result["missing_label_count"]
            missing_image_count += flat_result["missing_image_count"]
            imported_names.extend(flat_result["imported_names"])

        else:
            raise ValueError(f"不支持的数据集布局类型: {layout_type}")

        if overwrite_class_names and class_names:
            self.project_data["class_names"] = class_names[:]

        if progress_callback is not None:
            progress_callback(progress_state["current"], progress_state["total"], "导入完成")

        return {
            "ok": True,
            "dataset_root": str(dataset_root_path),
            "layout_type": layout_type,
            "dataset_yaml_path": str(dataset_yaml_path) if dataset_yaml_path else "",
            "class_names": class_names,
            "overwrite_class_names": overwrite_class_names,
            "import_train": import_train,
            "import_val": import_val,
            "imported_count": imported_count,
            "renamed_count": renamed_count,
            "missing_label_count": missing_label_count,
            "missing_image_count": missing_image_count,
            "imported_names": imported_names,
            "total_candidates": total_candidates,
        }

    def _detect_yolo_dataset_layout(self, dataset_root: Path) -> dict[str, Any]:
        """
        支持两类布局：
        1. split:
           images/train + labels/train (+ images/val + labels/val)
        2. flat:
           images + labels
        """
        dataset_yaml_path = dataset_root / "dataset.yaml"
        if not dataset_yaml_path.exists():
            alt_data_yaml = dataset_root / "data.yaml"
            dataset_yaml_path = alt_data_yaml if alt_data_yaml.exists() else None

        images_train_dir = dataset_root / "images" / "train"
        labels_train_dir = dataset_root / "labels" / "train"
        images_val_dir = dataset_root / "images" / "val"
        labels_val_dir = dataset_root / "labels" / "val"

        has_split_train = images_train_dir.exists() and labels_train_dir.exists()
        has_split_val = images_val_dir.exists() and labels_val_dir.exists()

        if has_split_train or has_split_val:
            return {
                "layout_type": "split",
                "dataset_yaml_path": dataset_yaml_path,
                "images_train_dir": images_train_dir if images_train_dir.exists() else None,
                "labels_train_dir": labels_train_dir if labels_train_dir.exists() else None,
                "images_val_dir": images_val_dir if images_val_dir.exists() else None,
                "labels_val_dir": labels_val_dir if labels_val_dir.exists() else None,
            }

        images_dir = dataset_root / "images"
        labels_dir = dataset_root / "labels"
        if images_dir.exists() and labels_dir.exists():
            return {
                "layout_type": "flat",
                "dataset_yaml_path": dataset_yaml_path,
                "images_dir": images_dir,
                "labels_dir": labels_dir,
            }

        raise ValueError(
            "未识别到可导入的 YOLO 数据集结构。\n\n"
            "支持的结构包括：\n"
            "1. images/train + labels/train (+ images/val + labels/val)\n"
            "2. images + labels"
        )

    def _load_yolo_dataset_classes(self, dataset_yaml_path: Path | None) -> list[str]:
        if dataset_yaml_path is None or not dataset_yaml_path.exists():
            return []

        data = load_yaml(dataset_yaml_path)
        names = data.get("names", [])

        if isinstance(names, list):
            return [str(x) for x in names]

        if isinstance(names, dict):
            def _sort_key(k: Any) -> int:
                try:
                    return int(k)
                except Exception:
                    return 10**9

            ordered_keys = sorted(names.keys(), key=_sort_key)
            return [str(names[k]) for k in ordered_keys]

        return []

    def _collect_yolo_pairs(self, images_dir: Path | None, labels_dir: Path | None) -> dict[str, Any]:
        if images_dir is None or not images_dir.exists():
            return {
                "image_paths": [],
                "matched_pairs": [],
                "missing_label_images": [],
                "missing_image_labels": [],
            }

        label_stem_to_path: dict[str, Path] = {}
        if labels_dir is not None and labels_dir.exists():
            for path in labels_dir.iterdir():
                if path.is_file() and path.suffix.lower() == ".txt":
                    label_stem_to_path[path.stem] = path

        image_paths: list[Path] = []
        matched_pairs: list[tuple[Path, Path | None]] = []
        missing_label_images: list[Path] = []

        for path in images_dir.iterdir():
            if path.is_file() and path.suffix.lower() in self.SUPPORTED_IMAGE_SUFFIXES:
                image_paths.append(path)
                label_path = label_stem_to_path.get(path.stem)
                matched_pairs.append((path, label_path))
                if label_path is None:
                    missing_label_images.append(path)

        image_stems = {p.stem for p in image_paths}
        missing_image_labels: list[Path] = []
        if labels_dir is not None and labels_dir.exists():
            for path in labels_dir.iterdir():
                if path.is_file() and path.suffix.lower() == ".txt":
                    if path.stem not in image_stems:
                        missing_image_labels.append(path)

        image_paths.sort()
        matched_pairs.sort(key=lambda x: x[0].name.lower())
        missing_label_images.sort()
        missing_image_labels.sort()

        return {
            "image_paths": image_paths,
            "matched_pairs": matched_pairs,
            "missing_label_images": missing_label_images,
            "missing_image_labels": missing_image_labels,
        }

    def _import_yolo_pairs_to_project(
        self,
        images_dir: Path | None,
        labels_dir: Path | None,
        progress_callback=None,
        progress_state: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        if images_dir is None or not images_dir.exists():
            return {
                "imported_count": 0,
                "renamed_count": 0,
                "missing_label_count": 0,
                "missing_image_count": 0,
                "imported_names": [],
            }

        pair_info = self._collect_yolo_pairs(images_dir, labels_dir)

        imported_count = 0
        renamed_count = 0
        imported_names: list[str] = []

        if progress_state is None:
            progress_state = {"current": 0, "total": len(pair_info["matched_pairs"])}

        for image_path, label_path in pair_info["matched_pairs"]:
            dst_image_path = self.images_dir / image_path.name
            renamed = False

            if dst_image_path.exists():
                dst_image_path = self._generate_non_duplicate_path(dst_image_path)
                renamed = True

            shutil.copy2(image_path, dst_image_path)

            dst_label_path = self.labels_dir / f"{dst_image_path.stem}.txt"
            if label_path is not None and label_path.exists():
                shutil.copy2(label_path, dst_label_path)
            else:
                dst_label_path.write_text("", encoding="utf-8")

            imported_count += 1
            if renamed:
                renamed_count += 1
            imported_names.append(dst_image_path.name)

            progress_state["current"] += 1
            if progress_callback is not None:
                progress_callback(
                    progress_state["current"],
                    progress_state["total"],
                    f"正在导入：{image_path.name}"
                )

        return {
            "imported_count": imported_count,
            "renamed_count": renamed_count,
            "missing_label_count": len(pair_info["missing_label_images"]),
            "missing_image_count": len(pair_info["missing_image_labels"]),
            "imported_names": imported_names,
        }

    def _build_ultralytics_runtime_yaml_data(
        self,
        ultra_export_root: Path,
        class_names: list[str],
    ) -> dict[str, Any]:
        return {
            "train": str((ultra_export_root / "images" / "train").resolve()).replace("\\", "/"),
            "val": str((ultra_export_root / "images" / "val").resolve()).replace("\\", "/"),
            "nc": len(class_names),
            "names": class_names,
        }
    
    def _normalize_export_model_path(self, model_value: str) -> str:
        value = str(model_value or "").strip()
        if not value:
            return ""
        path_obj = Path(value)
        if path_obj.exists():
            return str(path_obj.resolve()).replace("\\", "/")
        return value
    
    def _copy_model_into_export_dir(
        self,
        export_root: Path,
        source_model: str,
        target_filename: str,
    ) -> tuple[str, str]:
        """
        返回：
        - script_ref: 供生成脚本时使用的 Python 表达式字符串
        - copied_path: 实际复制后的文件路径；如果未复制则为空字符串

        规则：
        1. 如果 source_model 是存在的本地文件，则复制到 export_root/models/ 下
        2. 如果 source_model 不是本地文件（例如 yolov8n.pt），则不复制，直接原样返回
        """
        source_model = str(source_model or "").strip()
        if not source_model:
            return '""', ""

        src_path = Path(source_model)
        if src_path.exists() and src_path.is_file():
            models_dir = export_root / "models"
            models_dir.mkdir(parents=True, exist_ok=True)

            suffix = src_path.suffix or ".pt"
            if not target_filename.lower().endswith(suffix.lower()):
                target_filename = f"{Path(target_filename).stem}{suffix}"

            dst_path = models_dir / target_filename
            shutil.copy2(src_path, dst_path)

            script_ref = f'str(root / "models" / "{dst_path.name}")'
            return script_ref, str(dst_path)

        # 官方模型名或其它非本地路径，不复制，直接保留
        script_ref = repr(source_model)
        return script_ref, ""

    def _build_export_script_model_bundle(
        self,
        export_root: Path,
        train_mode: str,
        builtin_model: str,
        custom_model_path: str,
        resume_checkpoint: str,
        auto_use_current_best: bool,
        current_best_model: str,
    ) -> dict[str, str]:
        """
        解析导出脚本实际应使用的模型来源，并在需要时复制到导出目录。
        返回：
        {
            "mode": "new/finetune/resume",
            "effective_source": "...",
            "effective_model_script_ref": "...",          # new/finetune 用
            "effective_resume_script_ref": "...",         # resume 用
            "copied_model_path": "...",
            "copied_resume_path": "...",
            "raw_effective_model": "...",
            "raw_effective_resume": "...",
        }
        """
        spec = self._resolve_export_ultralytics_script_spec(
            train_mode=train_mode,
            builtin_model=builtin_model,
            custom_model_path=custom_model_path,
            resume_checkpoint=resume_checkpoint,
            auto_use_current_best=auto_use_current_best,
            current_best_model=current_best_model,
        )

        mode = spec["mode"]
        effective_source = spec["effective_source"]

        effective_model_script_ref = '""'
        effective_resume_script_ref = '""'
        copied_model_path = ""
        copied_resume_path = ""
        raw_effective_model = spec.get("effective_model", "")
        raw_effective_resume = spec.get("effective_resume_checkpoint", "")

        if mode in {"new", "finetune"}:
            target_name = "start_model.pt"
            if mode == "new":
                target_name = "builtin_model.pt"
            elif mode == "finetune":
                target_name = "finetune_start_model.pt"

            effective_model_script_ref, copied_model_path = self._copy_model_into_export_dir(
                export_root=export_root,
                source_model=raw_effective_model,
                target_filename=target_name,
            )

        elif mode == "resume":
            effective_resume_script_ref, copied_resume_path = self._copy_model_into_export_dir(
                export_root=export_root,
                source_model=raw_effective_resume,
                target_filename="resume_checkpoint.pt",
            )

        return {
            "mode": mode,
            "effective_source": effective_source,
            "effective_model_script_ref": effective_model_script_ref,
            "effective_resume_script_ref": effective_resume_script_ref,
            "copied_model_path": copied_model_path,
            "copied_resume_path": copied_resume_path,
            "raw_effective_model": raw_effective_model,
            "raw_effective_resume": raw_effective_resume,
        }

    def _resolve_export_ultralytics_script_spec(
        self,
        train_mode: str,
        builtin_model: str,
        custom_model_path: str,
        resume_checkpoint: str,
        auto_use_current_best: bool,
        current_best_model: str,
    ) -> dict[str, str]:
        mode = str(train_mode or "new").strip().lower()
        if mode not in {"new", "finetune", "resume"}:
            mode = "new"

        builtin_model = self._normalize_export_model_path(builtin_model)
        custom_model_path = self._normalize_export_model_path(custom_model_path)
        resume_checkpoint = self._normalize_export_model_path(resume_checkpoint)
        current_best_model = self._normalize_export_model_path(current_best_model)

        effective_model = builtin_model
        effective_source = "builtin_model"
        effective_resume = ""

        if mode == "new":
            effective_model = builtin_model
            effective_source = "builtin_model"

        elif mode == "finetune":
            if auto_use_current_best and current_best_model:
                effective_model = current_best_model
                effective_source = "current_best_model"
            elif custom_model_path:
                effective_model = custom_model_path
                effective_source = "custom_model_path"
            else:
                raise ValueError(
                    "导出 Ultralytics 微调脚本失败：\n"
                    "finetune 模式下未找到可用的微调起点。\n"
                    "请先设置 current_best_model 或自定义模型路径。"
                )

        elif mode == "resume":
            if resume_checkpoint:
                effective_resume = resume_checkpoint
                effective_source = "resume_checkpoint"
            elif custom_model_path:
                effective_resume = custom_model_path
                effective_source = "custom_model_path"
            else:
                raise ValueError(
                    "导出 Ultralytics 续训脚本失败：\n"
                    "resume 模式下未找到可用的续训起点。\n"
                    "请先设置 resume_checkpoint 或自定义模型路径。"
                )

        return {
            "mode": mode,
            "effective_model": effective_model,
            "effective_resume_checkpoint": effective_resume,
            "effective_source": effective_source,
        }

    def export_yolo_dataset(
        self,
        val_ratio: float = 0.2,
        split_seed: int = 42,
        dataset_dir_name: str = "yolo_dataset",
        generate_train_script: bool = True,
        train_script_type: str = "ultralytics",
        train_model: str = "yolov8n.pt",
        train_epochs: int = 100,
        train_imgsz: int = 640,
        train_batch: int = 16,
        train_device: str = "0",
        train_workers: int = 8,
        train_project: str = "runs/train",
        train_name: str = "exp",
        export_target: str = "ultralytics_only",
        generate_ultralytics_script: bool = True,
        ultra_model: str = "yolov8n.pt",
        ultra_epochs: int = 100,
        ultra_imgsz: int = 640,
        ultra_batch: int = 16,
        ultra_device: str = "auto",
        ultra_workers: int = 8,
        ultra_project: str = "runs/train",
        ultra_name: str = "exp",

        ultra_train_mode: str = "new",
        ultra_custom_model_path: str = "",
        ultra_resume_checkpoint: str = "",
        ultra_auto_use_current_best: bool = True,
        ultra_current_best_model: str = "",

        generate_legacy_script: bool = True,
        generate_yolov5_bat: bool = True,
        yolov5_root: str = "",
        legacy_export_dir: str = "",
        legacy_weights: str = "yolov5s.pt",
        legacy_epochs: int = 100,
        legacy_imgsz: int = 640,
        legacy_batch: int = 16,
        legacy_device: str = "0",
        legacy_workers: int = 8,
        legacy_project: str = "runs/train",
        legacy_name: str = "exp",
    ) -> dict[str, Any]:
        image_names = self.list_images()

        if not image_names:
            raise ValueError("当前项目中没有可导出的图片")

        if len(image_names) < 2:
            raise ValueError("至少需要 2 张图片才能划分 train/val")

        if not (0.0 < val_ratio < 1.0):
            raise ValueError("val_ratio 必须在 0 和 1 之间")

        normalized_target = str(export_target or self.EXPORT_TARGET_ULTRA).strip().lower()
        if normalized_target not in {
            self.EXPORT_TARGET_ULTRA,
            self.EXPORT_TARGET_LEGACY,
            self.EXPORT_TARGET_BOTH,
        }:
            normalized_target = self.EXPORT_TARGET_ULTRA

        class_names = self.project_data.get("class_names", [])

        ultra_export_root = self.exports_dir / dataset_dir_name
        legacy_export_root: Path | None = None

        if normalized_target in {self.EXPORT_TARGET_LEGACY, self.EXPORT_TARGET_BOTH}:
            if not legacy_export_dir:
                raise ValueError("导出 Legacy YOLOv5 训练包时，必须提供 legacy_export_dir")
            legacy_export_root = Path(legacy_export_dir).resolve()

            if yolov5_root:
                yolov5_root_path = Path(yolov5_root).resolve()
                self._guard_legacy_export_root(legacy_export_root, yolov5_root_path)

        generated_yaml_files: list[str] = []
        generated_scripts: list[str] = []
        export_warnings: list[str] = []

        ultra_info: dict[str, Any] | None = None
        legacy_info: dict[str, Any] | None = None
        ultra_runtime_yaml_path: Path | None = None

        if normalized_target in {self.EXPORT_TARGET_ULTRA, self.EXPORT_TARGET_BOTH}:
            ultra_info = self._prepare_export_bundle(
                export_root=ultra_export_root,
                image_names=image_names,
                val_ratio=val_ratio,
                split_seed=split_seed,
                class_names=class_names,
            )

            # 导出给手动训练的相对路径版
            ultra_dataset_yaml_path = ultra_export_root / "dataset.yaml"
            ultra_yaml_data = {
                "path": ".",
                "train": "images/train",
                "val": "images/val",
                "nc": len(class_names),
                "names": class_names,
            }
            save_yaml(ultra_yaml_data, ultra_dataset_yaml_path)
            generated_yaml_files.append(str(ultra_dataset_yaml_path))

            # 软件内一键训练专用的绝对路径版
            ultra_runtime_yaml_path = ultra_export_root / "dataset_runtime.yaml"
            ultra_runtime_yaml_data = self._build_ultralytics_runtime_yaml_data(
                ultra_export_root=ultra_export_root,
                class_names=class_names,
            )
            save_yaml(ultra_runtime_yaml_data, ultra_runtime_yaml_path)
            generated_yaml_files.append(str(ultra_runtime_yaml_path))

            if generate_ultralytics_script:
                generated_scripts.extend(
                    self._generate_ultralytics_scripts(
                        export_root=ultra_export_root,
                        train_model=ultra_model,
                        train_epochs=ultra_epochs,
                        train_imgsz=ultra_imgsz,
                        train_batch=ultra_batch,
                        train_device=ultra_device,
                        train_workers=ultra_workers,
                        train_project=ultra_project,
                        train_name=ultra_name,
                        train_mode=ultra_train_mode,
                        custom_model_path=ultra_custom_model_path,
                        resume_checkpoint=ultra_resume_checkpoint,
                        auto_use_current_best=ultra_auto_use_current_best,
                        current_best_model=ultra_current_best_model,
                    )
                )

        if normalized_target in {self.EXPORT_TARGET_LEGACY, self.EXPORT_TARGET_BOTH}:
            assert legacy_export_root is not None

            if generate_legacy_script and not yolov5_root:
                raise ValueError("导出 Legacy YOLOv5 训练包时，必须提供 yolov5_root")

            if yolov5_root:
                warning = self._validate_legacy_export_dir(Path(yolov5_root).resolve(), legacy_export_root)
                if warning:
                    export_warnings.append(warning)

            legacy_info = self._prepare_export_bundle(
                export_root=legacy_export_root,
                image_names=image_names,
                val_ratio=val_ratio,
                split_seed=split_seed,
                class_names=class_names,
            )

            dataset_yolov5_yaml_path = legacy_export_root / "dataset_yolov5.yaml"
            legacy_yaml_data = {
                "path": str(legacy_export_root).replace("\\", "/"),
                "train": "images/train",
                "val": "images/val",
                "nc": len(class_names),
                "names": class_names,
            }
            save_yaml(legacy_yaml_data, dataset_yolov5_yaml_path)
            generated_yaml_files.append(str(dataset_yolov5_yaml_path))

            legacy_dataset_yaml_path = legacy_export_root / "dataset.yaml"
            save_yaml(legacy_yaml_data, legacy_dataset_yaml_path)
            generated_yaml_files.append(str(legacy_dataset_yaml_path))

            if generate_legacy_script:
                generated_scripts.extend(
                    self._generate_legacy_yolov5_scripts(
                        export_root=legacy_export_root,
                        yolov5_root=yolov5_root,
                        legacy_weights=legacy_weights,
                        legacy_epochs=legacy_epochs,
                        legacy_imgsz=legacy_imgsz,
                        legacy_batch=legacy_batch,
                        legacy_device=legacy_device,
                        legacy_workers=legacy_workers,
                        legacy_project=legacy_project,
                        legacy_name=legacy_name,
                        generate_bat=generate_yolov5_bat,
                    )
                )

        if normalized_target == self.EXPORT_TARGET_ULTRA and generate_train_script and train_script_type == "ultralytics":
            if not generate_ultralytics_script:
                generate_ultralytics_script = True

        if normalized_target == self.EXPORT_TARGET_LEGACY and generate_train_script and train_script_type in {"yolov5", "legacy_yolov5"}:
            if not generate_legacy_script:
                generate_legacy_script = True

        if normalized_target == self.EXPORT_TARGET_ULTRA:
            export_root = ultra_export_root
            dataset_yaml_path = ultra_export_root / "dataset.yaml"
            total_images = int(ultra_info["total_images"]) if ultra_info else len(image_names)
            train_count = int(ultra_info["train_count"]) if ultra_info else 0
            val_count = int(ultra_info["val_count"]) if ultra_info else 0
            classes_txt_path = ultra_export_root / "classes.txt"
            split_info_path = ultra_export_root / "split_info.yaml"
        elif normalized_target == self.EXPORT_TARGET_LEGACY:
            assert legacy_export_root is not None
            export_root = legacy_export_root
            dataset_yaml_path = legacy_export_root / "dataset_yolov5.yaml"
            total_images = int(legacy_info["total_images"]) if legacy_info else len(image_names)
            train_count = int(legacy_info["train_count"]) if legacy_info else 0
            val_count = int(legacy_info["val_count"]) if legacy_info else 0
            classes_txt_path = legacy_export_root / "classes.txt"
            split_info_path = legacy_export_root / "split_info.yaml"
        else:
            export_root = ultra_export_root
            dataset_yaml_path = ultra_export_root / "dataset.yaml"
            total_images = int(ultra_info["total_images"]) if ultra_info else len(image_names)
            train_count = int(ultra_info["train_count"]) if ultra_info else 0
            val_count = int(ultra_info["val_count"]) if ultra_info else 0
            classes_txt_path = ultra_export_root / "classes.txt"
            split_info_path = ultra_export_root / "split_info.yaml"

        return {
            "export_root": export_root,
            "dataset_yaml_path": dataset_yaml_path,
            "runtime_dataset_yaml_path": ultra_runtime_yaml_path,
            "dataset_yolov5_yaml_path": (legacy_export_root / "dataset_yolov5.yaml") if legacy_export_root else None,
            "ultra_export_root": ultra_export_root if normalized_target in {self.EXPORT_TARGET_ULTRA, self.EXPORT_TARGET_BOTH} else None,
            "legacy_export_root": legacy_export_root,
            "generated_yaml_files": generated_yaml_files,
            "classes_txt_path": classes_txt_path,
            "split_info_path": split_info_path,
            "total_images": total_images,
            "labeled_count": sum(1 for name in image_names if self.has_annotation(name)),
            "unlabeled_count": sum(1 for name in image_names if not self.has_annotation(name)),
            "train_count": train_count,
            "val_count": val_count,
            "generated_scripts": generated_scripts,
            "export_target": normalized_target,
            "warnings": export_warnings,
        }

    def _prepare_export_bundle(
        self,
        export_root: Path,
        image_names: list[str],
        val_ratio: float,
        split_seed: int,
        class_names: list[str],
    ) -> dict[str, Any]:
        images_train_dir = export_root / "images" / "train"
        images_val_dir = export_root / "images" / "val"
        labels_train_dir = export_root / "labels" / "train"
        labels_val_dir = export_root / "labels" / "val"

        if export_root.exists():
            shutil.rmtree(export_root)

        images_train_dir.mkdir(parents=True, exist_ok=True)
        images_val_dir.mkdir(parents=True, exist_ok=True)
        labels_train_dir.mkdir(parents=True, exist_ok=True)
        labels_val_dir.mkdir(parents=True, exist_ok=True)

        rng = random.Random(split_seed)
        shuffled_names = image_names[:]
        rng.shuffle(shuffled_names)

        val_count = max(1, int(round(len(shuffled_names) * val_ratio)))
        if val_count >= len(shuffled_names):
            val_count = len(shuffled_names) - 1

        val_names = sorted(shuffled_names[:val_count])
        train_names = sorted(shuffled_names[val_count:])

        for image_name in train_names:
            self._copy_image_and_label_strict(image_name, images_train_dir, labels_train_dir)

        for image_name in val_names:
            self._copy_image_and_label_strict(image_name, images_val_dir, labels_val_dir)

        classes_txt_path = export_root / "classes.txt"
        with open(classes_txt_path, "w", encoding="utf-8") as f:
            for class_name in class_names:
                f.write(f"{class_name}\n")

        split_info_path = export_root / "split_info.yaml"
        split_info = {
            "total_images": len(image_names),
            "labeled_count": sum(1 for name in image_names if self.has_annotation(name)),
            "unlabeled_count": sum(1 for name in image_names if not self.has_annotation(name)),
            "train_count": len(train_names),
            "val_count": len(val_names),
            "val_ratio": val_ratio,
            "split_seed": split_seed,
            "train_images": train_names,
            "val_images": val_names,
        }
        save_yaml(split_info, split_info_path)

        return {
            "export_root": export_root,
            "train_names": train_names,
            "val_names": val_names,
            "total_images": len(image_names),
            "train_count": len(train_names),
            "val_count": len(val_names),
            "classes_txt_path": classes_txt_path,
            "split_info_path": split_info_path,
        }

    def _copy_image_and_label_strict(self, image_name: str, image_dst_dir: Path, label_dst_dir: Path) -> None:
        src_image_path = self.get_image_path(image_name)
        src_label_path = self.get_label_path(image_name)

        if not src_image_path.exists():
            raise FileNotFoundError("图片不存在: {}".format(src_image_path))

        dst_image_path = image_dst_dir / src_image_path.name
        dst_label_path = label_dst_dir / src_label_path.name

        shutil.copy2(src_image_path, dst_image_path)

        if src_label_path.exists():
            shutil.copy2(src_label_path, dst_label_path)
        else:
            dst_label_path.write_text("", encoding="utf-8")

    def _generate_ultralytics_scripts(
        self,
        export_root: Path,
        train_model: str,
        train_epochs: int,
        train_imgsz: int,
        train_batch: int,
        train_device: str,
        train_workers: int,
        train_project: str,
        train_name: str,
        train_mode: str = "new",
        custom_model_path: str = "",
        resume_checkpoint: str = "",
        auto_use_current_best: bool = True,
        current_best_model: str = "",
    ) -> list[str]:
        generated: list[str] = []

        bundle = self._build_export_script_model_bundle(
            export_root=export_root,
            train_mode=train_mode,
            builtin_model=train_model,
            custom_model_path=custom_model_path,
            resume_checkpoint=resume_checkpoint,
            auto_use_current_best=auto_use_current_best,
            current_best_model=current_best_model,
        )

        py_path = export_root / "train_ultralytics.py"

        header = (
            "from ultralytics import YOLO\n"
            "from pathlib import Path\n\n"
            "def main():\n"
            "    root = Path(__file__).resolve().parent\n"
        )

        if bundle["mode"] == "resume":
            py_content = (
                header
                + f"    resume_source = {bundle['effective_resume_script_ref']}\n"
                + "    model = YOLO(resume_source)\n"
                + "    model.train(resume=True)\n\n"
                + 'if __name__ == "__main__":\n'
                + "    main()\n"
            )
        else:
            py_content = (
                header
                + f"    model_source = {bundle['effective_model_script_ref']}\n"
                + "    model = YOLO(model_source)\n"
                + "    model.train(\n"
                + '        data=str(root / "dataset.yaml"),\n'
                + f"        epochs={train_epochs},\n"
                + f"        imgsz={train_imgsz},\n"
                + f"        batch={train_batch},\n"
                + f'        device="{train_device}",\n'
                + f"        workers={train_workers},\n"
                + f'        project=r"{train_project}",\n'
                + f'        name=r"{train_name}",\n'
                + "        exist_ok=True,\n"
                + "    )\n\n"
                + 'if __name__ == "__main__":\n'
                + "    main()\n"
            )

        py_path.write_text(py_content, encoding="utf-8")
        generated.append(str(py_path))

        info_path = export_root / "train_script_info.txt"
        info_lines = [
            f"mode: {bundle['mode']}",
            f"effective_source: {bundle['effective_source']}",
            f"builtin_model: {train_model}",
            f"custom_model_path: {custom_model_path}",
            f"current_best_model: {current_best_model}",
            f"resume_checkpoint: {resume_checkpoint}",
            f"raw_effective_model: {bundle['raw_effective_model']}",
            f"raw_effective_resume_checkpoint: {bundle['raw_effective_resume']}",
            f"copied_model_path: {bundle['copied_model_path']}",
            f"copied_resume_path: {bundle['copied_resume_path']}",
            f"epochs: {train_epochs}",
            f"imgsz: {train_imgsz}",
            f"batch: {train_batch}",
            f"device: {train_device}",
            f"workers: {train_workers}",
            f"project: {train_project}",
            f"name: {train_name}",
        ]
        info_path.write_text("\n".join(info_lines), encoding="utf-8")
        generated.append(str(info_path))

        return generated

    def _generate_legacy_yolov5_scripts(
        self,
        export_root: Path,
        yolov5_root: str,
        legacy_weights: str,
        legacy_epochs: int,
        legacy_imgsz: int,
        legacy_batch: int,
        legacy_device: str,
        legacy_workers: int,
        legacy_project: str,
        legacy_name: str,
        generate_bat: bool,
    ) -> list[str]:
        generated: list[str] = []

        yolov5_root_path = Path(yolov5_root).resolve()
        if not yolov5_root_path.exists():
            raise FileNotFoundError(f"yolov5_root 不存在: {yolov5_root_path}")

        train_py_path = yolov5_root_path / "train.py"
        if not train_py_path.exists():
            raise FileNotFoundError(f"在 yolov5_root 下未找到 train.py: {train_py_path}")

        script_py_path = export_root / "train_yolov5.py"
        py_content = (
            "import subprocess\n"
            "import sys\n"
            "from pathlib import Path\n\n"
            f'YOLOV5_ROOT = Path(r"{str(yolov5_root_path)}")\n'
            f'WEIGHTS = r"{legacy_weights}"\n\n'
            "def main():\n"
            "    root = Path(__file__).resolve().parent\n"
            '    data_yaml = root / "dataset_yolov5.yaml"\n\n'
            "    if not YOLOV5_ROOT.exists():\n"
            '        raise FileNotFoundError(f"YOLOv5 根目录不存在: {YOLOV5_ROOT}")\n'
            "    if not (YOLOV5_ROOT / 'train.py').exists():\n"
            '        raise FileNotFoundError(f"未找到 train.py: {YOLOV5_ROOT / \'train.py\'}")\n'
            "    if not data_yaml.exists():\n"
            '        raise FileNotFoundError(f"未找到数据集 yaml: {data_yaml}")\n\n'
            "    cmd = [\n"
            "        sys.executable,\n"
            '        "train.py",\n'
            f'        "--img", "{legacy_imgsz}",\n'
            f'        "--batch", "{legacy_batch}",\n'
            f'        "--epochs", "{legacy_epochs}",\n'
            '        "--data", str(data_yaml),\n'
            f'        "--weights", WEIGHTS,\n'
            f'        "--device", "{legacy_device}",\n'
            f'        "--workers", "{legacy_workers}",\n'
            f'        "--project", r"{legacy_project}",\n'
            f'        "--name", r"{legacy_name}",\n'
            "    ]\n"
            "    subprocess.run(cmd, cwd=str(YOLOV5_ROOT), check=True)\n\n"
            'if __name__ == "__main__":\n'
            "    main()\n"
        )
        script_py_path.write_text(py_content, encoding="utf-8")
        generated.append(str(script_py_path))

        if generate_bat:
            bat_path = export_root / "run_train_yolov5.bat"
            bat_content = (
                "@echo off\n"
                "setlocal\n"
                "cd /d %~dp0\n"
                "python train_yolov5.py\n"
                "pause\n"
            )
            bat_path.write_text(bat_content, encoding="utf-8")
            generated.append(str(bat_path))

        return generated

    def _guard_legacy_export_root(self, legacy_export_root: Path, yolov5_root: Path) -> None:
        legacy_export_root = legacy_export_root.resolve()
        yolov5_root = yolov5_root.resolve()

        dangerous_names = {
            ".git",
            "data",
            "models",
            "utils",
            "runs",
            "segment",
            "classify",
        }

        if legacy_export_root == yolov5_root:
            raise ValueError(
                "Legacy YOLOv5 训练包输出目录不能直接设置为 yolov5 根目录本身。\n\n"
                f"当前 yolov5_root: {yolov5_root}\n"
                f"当前 legacy_export_dir: {legacy_export_root}"
            )

        if legacy_export_root == yolov5_root.parent:
            raise ValueError(
                "Legacy YOLOv5 训练包输出目录不能设置为 yolov5 的父目录，"
                "否则可能误删仓库同级的 venv、数据集或其它目录。\n\n"
                f"当前 yolov5_root: {yolov5_root}\n"
                f"当前 legacy_export_dir: {legacy_export_root}"
            )

        if legacy_export_root.parent == yolov5_root and legacy_export_root.name.lower() in dangerous_names:
            raise ValueError(
                "Legacy YOLOv5 训练包输出目录不能设置为 yolov5 内置关键目录。\n\n"
                f"当前 legacy_export_dir: {legacy_export_root}"
            )

    def _validate_legacy_export_dir(self, yolov5_root: Path, legacy_export_root: Path) -> str | None:
        try:
            legacy_export_root.relative_to(yolov5_root)
            return None
        except ValueError:
            pass

        if legacy_export_root.parent.resolve() == yolov5_root.parent.resolve():
            return None

        return (
            "Legacy YOLOv5 训练包输出目录不在 yolov5 仓库内部，也不在其同级目录下。"
            f"\n当前 yolov5_root: {yolov5_root}"
            f"\n当前 legacy_export_dir: {legacy_export_root}"
            "\n这不会阻止导出，但可能增加后续路径管理复杂度。"
        )

    @staticmethod
    def _generate_non_duplicate_path(dst_path: Path) -> Path:
        parent = dst_path.parent
        stem = dst_path.stem
        suffix = dst_path.suffix

        idx = 1
        while True:
            new_path = parent / f"{stem}_{idx}{suffix}"
            if not new_path.exists():
                return new_path
            idx += 1