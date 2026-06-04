# -*- coding: utf-8 -*-
"""
数据制作处理后台 Worker

V7 功能：
1. 视频抽帧：支持按帧/按秒抽帧、递归扫描、按视频建子目录、模糊帧过滤、相似帧过滤。
2. ROI 批量裁剪：支持递归扫描、尺寸缩放、同步转换 YOLO txt 标签。
3. 图片打乱重命名：支持同步复制同名 YOLO txt 标签。
4. 数据集质量检查：检查图片损坏、标签缺失/多余、YOLO 格式错误、类别越界、坐标异常、类别统计。
"""

from __future__ import annotations

import csv
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
from PySide6.QtCore import QObject, Signal, Slot

from core.advanced_tools import now_stamp, write_text_report
from core.preprocess_manager import (
    IMAGE_EXTS,
    copy_images_to_project,
    ensure_dir,
    imread_unicode,
    imwrite_unicode,
    load_roi_json,
    norm_path,
    safe_stem,
    scan_images,
    scan_videos,
    scale_roi_to_image,
    unique_path,
)


@dataclass
class VideoExtractParams:
    input_path: str
    output_dir: str
    recursive: bool = False
    mode: str = "frame_interval"  # frame_interval / second_interval
    frame_interval: int = 30
    second_interval: float = 1.0
    start_sec: float = 0.0
    end_sec: float = 0.0  # <=0 表示到视频结束
    max_frames_per_video: int = 0  # <=0 不限制
    image_format: str = "jpg"
    jpg_quality: int = 95
    make_video_subdir: bool = True
    enable_blur_filter: bool = False
    blur_threshold: float = 80.0
    enable_similarity_filter: bool = False
    similarity_threshold: float = 4.0
    import_to_project: bool = False
    project_dir: str = ""


@dataclass
class RoiCropParams:
    input_dir: str
    roi_path: str
    output_dir: str
    recursive: bool = False
    scale_if_size_diff: bool = True
    image_format: str = "jpg"
    jpg_quality: int = 95
    convert_yolo_labels: bool = True
    min_label_visible_ratio: float = 0.20
    import_to_project: bool = False
    project_dir: str = ""


@dataclass
class RenameShuffleParams:
    input_dir: str
    output_dir: str
    recursive: bool = False
    prefix: str = "img"
    start_index: int = 1
    digits: int = 6
    seed: int = 42
    copy_txt_label: bool = True
    keep_ext: bool = True
    import_to_project: bool = False
    project_dir: str = ""


@dataclass
class DatasetCheckParams:
    input_dir: str
    recursive: bool = True
    class_names: Optional[List[str]] = None
    class_count: int = 0
    report_dir: str = ""
    allow_empty_txt: bool = True


class BaseWorker(QObject):
    log = Signal(str)
    progress = Signal(int, int, str)
    error = Signal(str)
    finished = Signal(bool, str, list)

    def __init__(self) -> None:
        super().__init__()
        self._cancelled = False

    @Slot()
    def cancel(self) -> None:
        self._cancelled = True

    def emit_log(self, msg: str) -> None:
        self.log.emit(str(msg))


# ============================================================
# 通用辅助函数
# ============================================================

def _laplacian_variance(frame) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _frame_diff_score(frame_a, frame_b) -> float:
    if frame_a is None or frame_b is None:
        return 999999.0
    a = cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY)
    a = cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA)
    b = cv2.resize(b, (64, 64), interpolation=cv2.INTER_AREA)
    return float(cv2.absdiff(a, b).mean())


def _parse_yolo_line(line: str) -> Optional[Tuple[int, float, float, float, float, List[str]]]:
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    try:
        cls_id = int(float(parts[0]))
        cx = float(parts[1])
        cy = float(parts[2])
        bw = float(parts[3])
        bh = float(parts[4])
        extras = parts[5:]
        return cls_id, cx, cy, bw, bh, extras
    except Exception:
        return None


def _convert_yolo_labels_for_crop(
    src_txt: Path,
    dst_txt: Path,
    image_w: int,
    image_h: int,
    crop_rect: Tuple[int, int, int, int],
    min_visible_ratio: float,
) -> Tuple[int, int, int]:
    """
    将原图 YOLO 标签转换到裁剪图坐标。
    返回：(原标签数量, 保留标签数量, 跳过/错误数量)
    """
    if not src_txt.exists():
        return 0, 0, 0

    x1, y1, x2, y2 = crop_rect
    crop_w = max(1, x2 - x1)
    crop_h = max(1, y2 - y1)
    kept_lines: List[str] = []
    total = 0
    skipped = 0

    for raw in src_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        total += 1
        parsed = _parse_yolo_line(raw)
        if parsed is None:
            skipped += 1
            continue
        cls_id, cx, cy, bw, bh, extras = parsed

        bx1 = (cx - bw / 2.0) * image_w
        by1 = (cy - bh / 2.0) * image_h
        bx2 = (cx + bw / 2.0) * image_w
        by2 = (cy + bh / 2.0) * image_h

        orig_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        if orig_area <= 0:
            skipped += 1
            continue

        ix1 = max(bx1, float(x1))
        iy1 = max(by1, float(y1))
        ix2 = min(bx2, float(x2))
        iy2 = min(by2, float(y2))
        inter_area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter_area <= 0:
            skipped += 1
            continue
        if inter_area / orig_area < float(min_visible_ratio):
            skipped += 1
            continue

        nx1 = ix1 - x1
        ny1 = iy1 - y1
        nx2 = ix2 - x1
        ny2 = iy2 - y1

        ncx = ((nx1 + nx2) / 2.0) / crop_w
        ncy = ((ny1 + ny2) / 2.0) / crop_h
        nbw = (nx2 - nx1) / crop_w
        nbh = (ny2 - ny1) / crop_h

        # 再做一次安全裁剪，防止浮点误差导致越界
        ncx = min(1.0, max(0.0, ncx))
        ncy = min(1.0, max(0.0, ncy))
        nbw = min(1.0, max(0.0, nbw))
        nbh = min(1.0, max(0.0, nbh))
        if nbw <= 0 or nbh <= 0:
            skipped += 1
            continue

        tail = (" " + " ".join(extras)) if extras else ""
        kept_lines.append(f"{cls_id} {ncx:.6f} {ncy:.6f} {nbw:.6f} {nbh:.6f}{tail}")

    dst_txt.parent.mkdir(parents=True, exist_ok=True)
    dst_txt.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")
    return total, len(kept_lines), skipped


# ============================================================
# 1. 视频抽帧 Worker
# ============================================================

class VideoExtractWorker(BaseWorker):
    def __init__(self, params: VideoExtractParams) -> None:
        super().__init__()
        self.params = params

    @Slot()
    def run(self) -> None:
        outputs: List[str] = []
        try:
            p = self.params
            out_root = ensure_dir(p.output_dir)
            videos = scan_videos(p.input_path, recursive=p.recursive)
            if not videos:
                self.finished.emit(False, "没有找到可处理的视频文件", outputs)
                return

            self.emit_log(f"找到视频数量：{len(videos)}")
            if p.enable_blur_filter:
                self.emit_log(f"已启用模糊过滤：Laplacian 方差 < {p.blur_threshold:.1f} 的帧会跳过")
            if p.enable_similarity_filter:
                self.emit_log(f"已启用相似帧过滤：与上一张已保存帧差异 < {p.similarity_threshold:.2f} 的帧会跳过")

            total = len(videos)
            for vi, video_path in enumerate(videos, start=1):
                if self._cancelled:
                    self.finished.emit(False, "任务已取消", outputs)
                    return

                self.progress.emit(vi - 1, total, video_path.name)
                self.emit_log(f"开始抽帧：{video_path}")
                dst_dir = out_root / safe_stem(video_path.stem) if p.make_video_subdir else out_root
                dst_dir.mkdir(parents=True, exist_ok=True)

                cap = cv2.VideoCapture(str(video_path))
                if not cap.isOpened():
                    self.emit_log(f"[跳过] 视频打开失败：{video_path}")
                    continue

                fps = cap.get(cv2.CAP_PROP_FPS)
                if not fps or fps <= 1e-6:
                    fps = 25.0

                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                start_frame = max(0, int(round(p.start_sec * fps)))
                end_frame = frame_count - 1 if p.end_sec <= 0 else int(round(p.end_sec * fps))
                if frame_count > 0:
                    end_frame = min(end_frame, frame_count - 1)

                if p.mode == "second_interval":
                    step = max(1, int(round(max(0.001, p.second_interval) * fps)))
                else:
                    step = max(1, int(p.frame_interval))

                saved = 0
                skipped_blur = 0
                skipped_similar = 0
                read_fail = 0
                frame_idx = start_frame
                last_saved_frame = None
                ext = p.image_format.lower().lstrip(".")

                while cap.isOpened():
                    if self._cancelled:
                        cap.release()
                        self.finished.emit(False, "任务已取消", outputs)
                        return
                    if end_frame >= 0 and frame_idx > end_frame:
                        break
                    if p.max_frames_per_video > 0 and saved >= p.max_frames_per_video:
                        break

                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        read_fail += 1
                        break

                    if p.enable_blur_filter:
                        blur_score = _laplacian_variance(frame)
                        if blur_score < float(p.blur_threshold):
                            skipped_blur += 1
                            frame_idx += step
                            continue

                    if p.enable_similarity_filter and last_saved_frame is not None:
                        diff_score = _frame_diff_score(frame, last_saved_frame)
                        if diff_score < float(p.similarity_threshold):
                            skipped_similar += 1
                            frame_idx += step
                            continue

                    out_name = f"{safe_stem(video_path.stem)}_frame_{frame_idx:06d}.{ext}"
                    out_path = unique_path(dst_dir / out_name)
                    if imwrite_unicode(out_path, frame, ext=ext, jpg_quality=p.jpg_quality):
                        outputs.append(str(out_path))
                        saved += 1
                        last_saved_frame = frame.copy()
                    else:
                        self.emit_log(f"[失败] 写入图片失败：{out_path}")

                    frame_idx += step

                cap.release()
                self.emit_log(
                    f"完成：{video_path.name}，输出 {saved} 张，"
                    f"模糊跳过 {skipped_blur}，相似跳过 {skipped_similar}，读取失败 {read_fail}"
                )
                self.progress.emit(vi, total, video_path.name)

            if p.import_to_project and p.project_dir:
                n = copy_images_to_project(outputs, p.project_dir)
                self.emit_log(f"已导入当前项目 images：{n} 张")

            report = write_text_report(
                out_root / f"process_report_video_extract_{now_stamp()}.txt",
                "视频抽帧处理结果报告",
                [
                    f"输入：{p.input_path}",
                    f"输出目录：{p.output_dir}",
                    f"递归扫描：{p.recursive}",
                    f"抽帧模式：{p.mode}",
                    f"帧间隔：{p.frame_interval}",
                    f"秒间隔：{p.second_interval}",
                    f"每视频最多输出：{p.max_frames_per_video}",
                    f"模糊过滤：{p.enable_blur_filter}, 阈值={p.blur_threshold}",
                    f"相似过滤：{p.enable_similarity_filter}, 阈值={p.similarity_threshold}",
                    f"视频数量：{len(videos)}",
                    f"输出图片数量：{len(outputs)}",
                ],
            )
            self.emit_log(f"处理报告已保存：{report}")
            outputs.append(str(report))

            self.finished.emit(True, f"视频抽帧完成，共输出 {len(outputs) - 1} 张图片", outputs)
        except Exception as e:
            self.error.emit(str(e))
            self.finished.emit(False, f"视频抽帧异常：{e}", outputs)


# ============================================================
# 2. ROI 裁剪 Worker
# ============================================================

class RoiCropWorker(BaseWorker):
    def __init__(self, params: RoiCropParams) -> None:
        super().__init__()
        self.params = params

    @Slot()
    def run(self) -> None:
        outputs: List[str] = []
        try:
            p = self.params
            roi = load_roi_json(p.roi_path)
            images = scan_images(p.input_dir, recursive=p.recursive)
            out_dir = ensure_dir(p.output_dir)
            if not images:
                self.finished.emit(False, "没有找到可裁剪的图片", outputs)
                return

            self.emit_log(f"找到图片数量：{len(images)}，递归扫描：{p.recursive}")
            if p.recursive:
                self.emit_log("递归模式已开启：会处理输入目录及其所有下级子文件夹中的图片，并在输出目录中保留子文件夹层级。")
            if p.convert_yolo_labels:
                self.emit_log(f"已启用 YOLO 标签坐标同步转换，最小保留可见比例：{p.min_label_visible_ratio:.2f}")

            total = len(images)
            src_w = int(roi["image_width"])
            src_h = int(roi["image_height"])
            ext = p.image_format.lower().lstrip(".")
            label_total = 0
            label_kept = 0
            label_skipped = 0
            label_files_written = 0

            for idx, img_path in enumerate(images, start=1):
                if self._cancelled:
                    self.finished.emit(False, "任务已取消", outputs)
                    return

                self.progress.emit(idx - 1, total, img_path.name)
                img = imread_unicode(img_path)
                if img is None:
                    self.emit_log(f"[跳过] 图片读取失败：{img_path}")
                    continue

                h, w = img.shape[:2]
                if w == src_w and h == src_h:
                    x1, y1, x2, y2 = int(roi["x1"]), int(roi["y1"]), int(roi["x2"]), int(roi["y2"])
                else:
                    if not p.scale_if_size_diff:
                        self.emit_log(f"[跳过] 尺寸不一致：{img_path.name}，图片={w}x{h}，ROI基准={src_w}x{src_h}")
                        continue
                    x1, y1, x2, y2 = scale_roi_to_image(roi, w, h)

                crop = img[y1:y2, x1:x2]
                if crop.size == 0:
                    self.emit_log(f"[跳过] ROI 裁剪为空：{img_path.name}")
                    continue

                if p.recursive:
                    try:
                        rel_parent = img_path.parent.relative_to(norm_path(p.input_dir))
                    except Exception:
                        rel_parent = Path()
                    target_dir = out_dir / rel_parent
                else:
                    target_dir = out_dir
                target_dir.mkdir(parents=True, exist_ok=True)

                out_path = unique_path(target_dir / f"{safe_stem(img_path.stem)}_crop.{ext}")
                if imwrite_unicode(out_path, crop, ext=ext, jpg_quality=p.jpg_quality):
                    outputs.append(str(out_path))
                    if p.convert_yolo_labels:
                        src_txt = img_path.with_suffix(".txt")
                        if src_txt.exists():
                            dst_txt = out_path.with_suffix(".txt")
                            t, k, s = _convert_yolo_labels_for_crop(
                                src_txt=src_txt,
                                dst_txt=dst_txt,
                                image_w=w,
                                image_h=h,
                                crop_rect=(x1, y1, x2, y2),
                                min_visible_ratio=max(0.0, min(1.0, float(p.min_label_visible_ratio))),
                            )
                            label_total += t
                            label_kept += k
                            label_skipped += s
                            label_files_written += 1
                else:
                    self.emit_log(f"[失败] 写入裁剪图失败：{out_path}")

                self.progress.emit(idx, total, img_path.name)

            if p.convert_yolo_labels:
                self.emit_log(
                    f"标签转换统计：处理标签文件 {label_files_written} 个，"
                    f"原框 {label_total} 个，保留 {label_kept} 个，跳过 {label_skipped} 个"
                )

            if p.import_to_project and p.project_dir:
                n = copy_images_to_project(outputs, p.project_dir)
                self.emit_log(f"已导入当前项目 images：{n} 张")

            report = write_text_report(
                out_dir / f"process_report_roi_crop_{now_stamp()}.txt",
                "ROI 批量裁剪处理结果报告",
                [
                    f"输入目录：{p.input_dir}",
                    f"ROI文件：{p.roi_path}",
                    f"输出目录：{p.output_dir}",
                    f"递归扫描：{p.recursive}",
                    f"尺寸不一致时缩放ROI：{p.scale_if_size_diff}",
                    f"同步转换YOLO标签：{p.convert_yolo_labels}",
                    f"标签最小保留比例：{p.min_label_visible_ratio}",
                    f"输入图片数量：{len(images)}",
                    f"输出图片数量：{len(outputs)}",
                    f"处理标签文件：{label_files_written}",
                    f"原始标签框：{label_total}",
                    f"保留标签框：{label_kept}",
                    f"跳过标签框：{label_skipped}",
                ],
            )
            self.emit_log(f"处理报告已保存：{report}")
            outputs.append(str(report))

            self.finished.emit(True, f"ROI 批量裁剪完成，共输出 {len(outputs) - 1} 张图片", outputs)
        except Exception as e:
            self.error.emit(str(e))
            self.finished.emit(False, f"ROI 批量裁剪异常：{e}", outputs)


# ============================================================
# 3. 打乱重命名 Worker
# ============================================================

class RenameShuffleWorker(BaseWorker):
    def __init__(self, params: RenameShuffleParams) -> None:
        super().__init__()
        self.params = params

    @Slot()
    def run(self) -> None:
        outputs: List[str] = []
        try:
            p = self.params
            images = scan_images(p.input_dir, recursive=p.recursive)
            out_dir = ensure_dir(p.output_dir)
            if not images:
                self.finished.emit(False, "没有找到可处理的图片", outputs)
                return

            rng = random.Random(int(p.seed))
            rng.shuffle(images)
            total = len(images)
            self.emit_log(f"找到图片数量：{total}，随机种子：{p.seed}")

            prefix = safe_stem(p.prefix)
            for idx, img_path in enumerate(images, start=0):
                if self._cancelled:
                    self.finished.emit(False, "任务已取消", outputs)
                    return

                number = p.start_index + idx
                suffix = img_path.suffix if p.keep_ext else ".jpg"
                new_stem = f"{prefix}_{number:0{int(p.digits)}d}"
                dst_img = unique_path(out_dir / f"{new_stem}{suffix.lower()}")

                self.progress.emit(idx, total, img_path.name)
                shutil.copy2(str(img_path), str(dst_img))
                outputs.append(str(dst_img))

                if p.copy_txt_label:
                    src_txt = img_path.with_suffix(".txt")
                    if src_txt.exists():
                        dst_txt = dst_img.with_suffix(".txt")
                        shutil.copy2(str(src_txt), str(dst_txt))

                self.progress.emit(idx + 1, total, img_path.name)

            if p.import_to_project and p.project_dir:
                n = copy_images_to_project(outputs, p.project_dir)
                self.emit_log(f"已导入当前项目 images：{n} 张")

            report = write_text_report(
                out_dir / f"process_report_rename_shuffle_{now_stamp()}.txt",
                "图片打乱与重命名处理结果报告",
                [
                    f"输入目录：{p.input_dir}",
                    f"输出目录：{p.output_dir}",
                    f"递归扫描：{p.recursive}",
                    f"文件名前缀：{p.prefix}",
                    f"起始编号：{p.start_index}",
                    f"编号位数：{p.digits}",
                    f"随机种子：{p.seed}",
                    f"同步复制txt标签：{p.copy_txt_label}",
                    f"保持原扩展名：{p.keep_ext}",
                    f"输入图片数量：{len(images)}",
                    f"输出图片数量：{len(outputs)}",
                ],
            )
            self.emit_log(f"处理报告已保存：{report}")
            outputs.append(str(report))

            self.finished.emit(True, f"图片打乱重命名完成，共输出 {len(outputs) - 1} 张图片", outputs)
        except Exception as e:
            self.error.emit(str(e))
            self.finished.emit(False, f"图片打乱重命名异常：{e}", outputs)


# ============================================================
# 4. 数据集质量检查 Worker
# ============================================================

class DatasetCheckWorker(BaseWorker):
    def __init__(self, params: DatasetCheckParams) -> None:
        super().__init__()
        self.params = params

    def _check_label_file(self, txt_path: Path, class_count: int) -> Tuple[List[str], Dict[int, int], int]:
        issues: List[str] = []
        cls_counter: Dict[int, int] = {}
        box_count = 0
        lines = txt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        for line_no, line in enumerate(lines, start=1):
            raw = line.strip()
            if not raw:
                continue
            parsed = _parse_yolo_line(raw)
            if parsed is None:
                issues.append(f"标签格式错误：{txt_path.name}:L{line_no} -> {raw}")
                continue
            cls_id, cx, cy, bw, bh, _extras = parsed
            box_count += 1
            cls_counter[cls_id] = cls_counter.get(cls_id, 0) + 1
            if class_count > 0 and not (0 <= cls_id < class_count):
                issues.append(f"类别ID越界：{txt_path.name}:L{line_no} class_id={cls_id}, class_count={class_count}")
            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                issues.append(f"坐标异常：{txt_path.name}:L{line_no} -> cx={cx}, cy={cy}, w={bw}, h={bh}")
            if cx - bw / 2.0 < 0 or cx + bw / 2.0 > 1 or cy - bh / 2.0 < 0 or cy + bh / 2.0 > 1:
                issues.append(f"标注框超出图片边界：{txt_path.name}:L{line_no}")
        return issues, cls_counter, box_count

    @Slot()
    def run(self) -> None:
        outputs: List[str] = []
        try:
            p = self.params
            input_dir = norm_path(p.input_dir)
            images = scan_images(input_dir, recursive=p.recursive)
            if not images:
                self.finished.emit(False, "没有找到可检查的图片", outputs)
                return

            class_names = list(p.class_names or [])
            class_count = int(p.class_count or len(class_names) or 0)
            report_root = ensure_dir(p.report_dir or (input_dir / "dataset_check_report"))
            issues: List[str] = []
            image_rows: List[List[str]] = []
            cls_counter: Dict[int, int] = {}
            size_counter: Dict[str, int] = {}

            missing_label = 0
            empty_label = 0
            damaged_image = 0
            total_boxes = 0

            image_set = {img.with_suffix("").resolve() for img in images}
            txts = [x for x in input_dir.glob("**/*.txt" if p.recursive else "*.txt") if x.is_file()]
            orphan_txts = [txt for txt in txts if txt.with_suffix("").resolve() not in image_set]

            total = len(images)
            for idx, img_path in enumerate(images, start=1):
                if self._cancelled:
                    self.finished.emit(False, "任务已取消", outputs)
                    return
                self.progress.emit(idx - 1, total, img_path.name)

                img = imread_unicode(img_path)
                if img is None:
                    damaged_image += 1
                    issues.append(f"图片读取失败：{img_path}")
                    image_rows.append([str(img_path), "DAMAGED", "", "", ""])
                    continue
                h, w = img.shape[:2]
                size_key = f"{w}x{h}"
                size_counter[size_key] = size_counter.get(size_key, 0) + 1

                txt_path = img_path.with_suffix(".txt")
                if not txt_path.exists():
                    missing_label += 1
                    issues.append(f"缺少同名标签：{img_path}")
                    image_rows.append([str(img_path), "MISSING_LABEL", size_key, "0", ""])
                    continue

                label_issues, local_counter, box_count = self._check_label_file(txt_path, class_count)
                total_boxes += box_count
                for cid, n in local_counter.items():
                    cls_counter[cid] = cls_counter.get(cid, 0) + n
                issues.extend(label_issues)

                if box_count <= 0:
                    empty_label += 1
                    if not p.allow_empty_txt:
                        issues.append(f"空标签文件：{txt_path}")

                image_rows.append([str(img_path), "OK" if not label_issues else "LABEL_ISSUE", size_key, str(box_count), "; ".join(label_issues[:3])])
                self.progress.emit(idx, total, img_path.name)

            for txt in orphan_txts:
                issues.append(f"多余标签文件：{txt}")

            report_txt = report_root / "dataset_quality_report.txt"
            report_csv = report_root / "dataset_quality_images.csv"

            lines: List[str] = []
            lines.append("数据集质量检查报告")
            lines.append("=" * 60)
            lines.append(f"输入目录：{input_dir}")
            lines.append(f"递归扫描：{p.recursive}")
            lines.append(f"图片总数：{len(images)}")
            lines.append(f"标签txt总数：{len(txts)}")
            lines.append(f"损坏/无法读取图片：{damaged_image}")
            lines.append(f"缺少同名txt标签：{missing_label}")
            lines.append(f"空标签txt：{empty_label}")
            lines.append(f"多余txt标签：{len(orphan_txts)}")
            lines.append(f"总标注框数量：{total_boxes}")
            lines.append(f"问题数量：{len(issues)}")
            lines.append("")
            lines.append("类别统计：")
            if class_count > 0:
                for cid in range(class_count):
                    name = class_names[cid] if 0 <= cid < len(class_names) else f"class_{cid}"
                    lines.append(f"  [{cid}] {name}: {cls_counter.get(cid, 0)}")
            else:
                for cid in sorted(cls_counter):
                    lines.append(f"  [{cid}]: {cls_counter[cid]}")
            lines.append("")
            lines.append("图片尺寸分布：")
            for key, n in sorted(size_counter.items(), key=lambda kv: (-kv[1], kv[0])):
                lines.append(f"  {key}: {n}")
            lines.append("")
            lines.append("问题明细：")
            if issues:
                for item in issues:
                    lines.append(f"- {item}")
            else:
                lines.append("未发现明显问题。")

            report_txt.write_text("\n".join(lines), encoding="utf-8")
            with report_csv.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(["image_path", "status", "size", "box_count", "issue_preview"])
                writer.writerows(image_rows)

            outputs.extend([str(report_txt), str(report_csv)])
            self.emit_log("\n".join(lines[:40]))
            if len(lines) > 40:
                self.emit_log(f"完整报告已保存：{report_txt}")
            self.finished.emit(True, f"数据集质量检查完成，发现问题 {len(issues)} 项，报告已保存到：{report_root}", outputs)
        except Exception as e:
            self.error.emit(str(e))
            self.finished.emit(False, f"数据集质量检查异常：{e}", outputs)
