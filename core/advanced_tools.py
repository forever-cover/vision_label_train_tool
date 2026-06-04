# -*- coding: utf-8 -*-
"""
V8 工程化增强工具：
1. 数据集统计
2. 低质量数据清理
3. 预标注审核统计
4. 模型版本扫描
5. 项目打包/迁移

本文件尽量不依赖界面，便于后续复用。
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2

from core.preprocess_manager import IMAGE_EXTS, ensure_dir, imread_unicode, norm_path, scan_images, unique_path

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None


@dataclass
class DatasetStats:
    input_dir: str
    recursive: bool
    image_count: int
    txt_count: int
    missing_txt_count: int
    orphan_txt_count: int
    empty_txt_count: int
    damaged_image_count: int
    total_box_count: int
    class_counter: Dict[int, int]
    size_counter: Dict[str, int]
    box_per_image_counter: Dict[int, int]
    issues: List[str]


def now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def write_text_report(path: str | Path, title: str, lines: Iterable[str]) -> Path:
    p = norm_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    content = [title, "=" * 80, f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ""]
    content.extend(str(x) for x in lines)
    p.write_text("\n".join(content), encoding="utf-8")
    return p


def yolo_parse_line(line: str) -> Optional[Tuple[int, float, float, float, float]]:
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    try:
        return int(float(parts[0])), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
    except Exception:
        return None



def _replace_path_part(path: Path, old: str, new: str) -> Path | None:
    """把路径中的某一级目录名替换掉；用于 images/train -> labels/train。"""
    parts = list(path.parts)
    lower_parts = [x.lower() for x in parts]
    if old.lower() not in lower_parts:
        return None
    idx = lower_parts.index(old.lower())
    parts[idx] = new
    return Path(*parts)


def _label_candidates_for_image(img_path: Path) -> List[Path]:
    """兼容两种常见标签布局：
    1. 图片同目录同名 txt：xxx/images/a.jpg + xxx/images/a.txt
    2. 标准 YOLO 布局：xxx/images/train/a.jpg + xxx/labels/train/a.txt
    """
    candidates: List[Path] = [img_path.with_suffix('.txt')]
    yolo_label = _replace_path_part(img_path.with_suffix('.txt'), 'images', 'labels')
    if yolo_label is not None:
        candidates.append(yolo_label)

    # 去重并保持顺序
    unique: List[Path] = []
    seen = set()
    for p in candidates:
        key = str(p).lower()
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def _scan_candidate_txts(root: Path, recursive: bool) -> List[Path]:
    """扫描可能的标签 txt。
    支持用户选择：
    - dataset 根目录
    - images
    - images/train
    - 单层图片目录
    """
    txts: List[Path] = []

    def add_from_dir(d: Path) -> None:
        if d.exists() and d.is_dir():
            pattern = '**/*.txt' if recursive else '*.txt'
            txts.extend([x for x in d.glob(pattern) if x.is_file()])

    add_from_dir(root)

    # 如果选择的是 dataset 根目录，补扫 root/labels
    labels_dir = root / 'labels'
    add_from_dir(labels_dir)

    # 如果选择的是 images 或 images/train，补扫对应 labels 或 labels/train
    mapped_label_dir = _replace_path_part(root, 'images', 'labels')
    if mapped_label_dir is not None:
        add_from_dir(mapped_label_dir)

    # 去重
    unique: List[Path] = []
    seen = set()
    for p in txts:
        try:
            key = str(p.resolve()).lower()
        except Exception:
            key = str(p).lower()
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def scan_dataset_stats(input_dir: str | Path, recursive: bool = True, class_count: int = 0) -> DatasetStats:
    """统计数据集质量。

    兼容两种标签组织方式：
    1. 图片同目录同名标签：image.jpg / image.txt
    2. 标准 YOLO 目录：images/train/image.jpg 对应 labels/train/image.txt

    注意：用户可以选择 dataset 根目录、images 目录、images/train 目录，均会尽量自动匹配标签。
    """
    root = norm_path(input_dir)
    images = scan_images(root, recursive=recursive)
    txts = _scan_candidate_txts(root, recursive=recursive)

    missing_txt = 0
    empty_txt = 0
    damaged = 0
    total_boxes = 0
    class_counter: Dict[int, int] = {}
    size_counter: Dict[str, int] = {}
    box_per_image_counter: Dict[int, int] = {}
    issues: List[str] = []
    matched_txts: set[str] = set()

    for img_path in images:
        img = imread_unicode(img_path)
        if img is None:
            damaged += 1
            issues.append(f"图片无法读取：{img_path}")
            continue
        h, w = img.shape[:2]
        size_counter[f"{w}x{h}"] = size_counter.get(f"{w}x{h}", 0) + 1

        txt = None
        for candidate in _label_candidates_for_image(img_path):
            if candidate.exists():
                txt = candidate
                break

        if txt is None:
            missing_txt += 1
            issues.append(f"缺少标签：{img_path}（已检查同目录txt和YOLO labels目录）")
            box_per_image_counter[0] = box_per_image_counter.get(0, 0) + 1
            continue

        try:
            matched_txts.add(str(txt.resolve()).lower())
        except Exception:
            matched_txts.add(str(txt).lower())

        box_count = 0
        for line_no, raw in enumerate(txt.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
            raw = raw.strip()
            if not raw:
                continue
            parsed = yolo_parse_line(raw)
            if parsed is None:
                issues.append(f"标签格式错误：{txt}:L{line_no} -> {raw}")
                continue
            cid, cx, cy, bw, bh = parsed
            box_count += 1
            total_boxes += 1
            class_counter[cid] = class_counter.get(cid, 0) + 1
            if class_count > 0 and not (0 <= cid < class_count):
                issues.append(f"类别ID越界：{txt}:L{line_no} class_id={cid}, class_count={class_count}")
            if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
                issues.append(f"坐标范围异常：{txt}:L{line_no} -> {raw}")
            if cx - bw / 2 < 0 or cx + bw / 2 > 1 or cy - bh / 2 < 0 or cy + bh / 2 > 1:
                issues.append(f"标注框超出图片边界：{txt}:L{line_no}")
        if box_count <= 0:
            empty_txt += 1
        box_per_image_counter[box_count] = box_per_image_counter.get(box_count, 0) + 1

    orphan_txts: List[Path] = []
    for txt in txts:
        try:
            key = str(txt.resolve()).lower()
        except Exception:
            key = str(txt).lower()
        if key not in matched_txts:
            # 避免把普通说明文档误算太多；这里仍然列为多余 txt，方便用户检查。
            orphan_txts.append(txt)
            issues.append(f"多余标签文件：{txt}")

    return DatasetStats(
        input_dir=str(root), recursive=recursive, image_count=len(images), txt_count=len(txts),
        missing_txt_count=missing_txt, orphan_txt_count=len(orphan_txts), empty_txt_count=empty_txt,
        damaged_image_count=damaged, total_box_count=total_boxes, class_counter=class_counter,
        size_counter=size_counter, box_per_image_counter=box_per_image_counter, issues=issues,
    )

def save_dataset_stats_report(stats: DatasetStats, report_dir: str | Path, class_names: Optional[List[str]] = None) -> Tuple[Path, Path]:
    out = ensure_dir(report_dir)
    class_names = class_names or []
    lines: List[str] = []
    lines.append(f"输入目录：{stats.input_dir}")
    lines.append(f"递归扫描：{stats.recursive}")
    lines.append(f"图片数量：{stats.image_count}")
    lines.append(f"txt数量：{stats.txt_count}")
    lines.append(f"标注框总数：{stats.total_box_count}")
    lines.append(f"缺少标签图片：{stats.missing_txt_count}")
    lines.append(f"空标签文件：{stats.empty_txt_count}")
    lines.append(f"多余txt标签：{stats.orphan_txt_count}")
    lines.append(f"损坏/不可读取图片：{stats.damaged_image_count}")
    lines.append(f"问题数量：{len(stats.issues)}")
    lines.append("")
    lines.append("类别分布：")
    for cid in sorted(stats.class_counter):
        name = class_names[cid] if 0 <= cid < len(class_names) else f"class_{cid}"
        lines.append(f"  [{cid}] {name}: {stats.class_counter[cid]}")
    if not stats.class_counter:
        lines.append("  无标注框")
    lines.append("")
    lines.append("图片尺寸分布：")
    for key, n in sorted(stats.size_counter.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"  {key}: {n}")
    lines.append("")
    lines.append("每图框数量分布：")
    for box_count, n in sorted(stats.box_per_image_counter.items()):
        lines.append(f"  {box_count}框/图: {n}张")
    lines.append("")
    lines.append("问题明细：")
    if stats.issues:
        lines.extend(f"- {x}" for x in stats.issues)
    else:
        lines.append("未发现明显问题。")

    txt_path = write_text_report(out / f"dataset_stats_{now_stamp()}.txt", "数据集统计与质量报告", lines)
    csv_path = out / f"dataset_stats_{now_stamp()}.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["type", "key", "value"])
        writer.writerow(["summary", "image_count", stats.image_count])
        writer.writerow(["summary", "txt_count", stats.txt_count])
        writer.writerow(["summary", "total_box_count", stats.total_box_count])
        writer.writerow(["summary", "missing_txt_count", stats.missing_txt_count])
        writer.writerow(["summary", "empty_txt_count", stats.empty_txt_count])
        writer.writerow(["summary", "orphan_txt_count", stats.orphan_txt_count])
        writer.writerow(["summary", "damaged_image_count", stats.damaged_image_count])
        for cid, n in sorted(stats.class_counter.items()):
            writer.writerow(["class", cid, n])
        for size, n in sorted(stats.size_counter.items()):
            writer.writerow(["size", size, n])
        for k, n in sorted(stats.box_per_image_counter.items()):
            writer.writerow(["boxes_per_image", k, n])
        for issue in stats.issues:
            writer.writerow(["issue", issue, ""])
    return txt_path, csv_path


def blur_score(path: Path) -> float:
    img = imread_unicode(path)
    if img is None:
        return -1.0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def average_hash(path: Path, hash_size: int = 8) -> str:
    img = imread_unicode(path)
    if img is None:
        return ""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    avg = small.mean()
    bits = (small > avg).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return f"{value:0{hash_size * hash_size // 4}x}"


def move_pair_to_quarantine(img_path: Path, quarantine_dir: Path, reason: str, move_txt: bool = True) -> Tuple[Path, Optional[Path]]:
    target_dir = ensure_dir(quarantine_dir / reason)
    dst_img = unique_path(target_dir / img_path.name)
    shutil.move(str(img_path), str(dst_img))
    dst_txt = None
    txt = img_path.with_suffix(".txt")
    if move_txt and txt.exists():
        dst_txt = unique_path(target_dir / txt.name)
        shutil.move(str(txt), str(dst_txt))
    return dst_img, dst_txt


def export_project_zip(project_dir: str | Path, zip_path: str | Path, include_runs: bool = False) -> Path:
    root = norm_path(project_dir)
    zip_p = norm_path(zip_path)
    zip_p.parent.mkdir(parents=True, exist_ok=True)
    include_names = {"project.yaml", "images", "labels", "labels_meta", "models", "configs"}
    if include_runs:
        include_names.add("runs")
    with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in include_names:
            p = root / name
            if not p.exists():
                continue
            if p.is_file():
                zf.write(p, arcname=p.name)
            else:
                for f in p.rglob("*"):
                    if f.is_file():
                        zf.write(f, arcname=str(f.relative_to(root)))
    return zip_p


def import_project_zip(zip_path: str | Path, target_dir: str | Path) -> Path:
    z = norm_path(zip_path)
    out = ensure_dir(target_dir)
    with zipfile.ZipFile(z, "r") as zf:
        zf.extractall(out)
    return out


def scan_model_versions(project_dir: str | Path) -> List[Dict[str, Any]]:
    root = norm_path(project_dir)
    candidates: List[Path] = []
    for sub in ["models", "runs"]:
        p = root / sub
        if p.exists():
            candidates.extend([x for x in p.rglob("*.pt") if x.is_file()])
    # 去重
    seen = set()
    rows = []
    for p in candidates:
        rp = str(p.resolve())
        if rp in seen:
            continue
        seen.add(rp)
        st = p.stat()
        rows.append({
            "name": p.name,
            "path": str(p),
            "mtime": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            "size_mb": round(st.st_size / 1024 / 1024, 2),
            "source": "models" if "models" in p.parts else "runs",
        })
    rows.sort(key=lambda x: x["mtime"], reverse=True)
    return rows


def set_current_best_model(project_data: Dict[str, Any], model_path: str) -> Dict[str, Any]:
    state = project_data.get("training_state") or {}
    state["auto_use_current_best"] = True
    state["current_best_model"] = str(model_path)
    state["current_best_model_versioned"] = str(model_path)
    state["current_best_version"] = Path(model_path).stem
    project_data["training_state"] = state
    return project_data


def save_project_yaml(project_data: Dict[str, Any]) -> None:
    if yaml is None:
        raise RuntimeError("未安装 PyYAML，无法直接写入 project.yaml")
    root = Path(project_data.get("project_root", ""))
    if not root:
        raise RuntimeError("project_data 缺少 project_root")
    p = root / "project.yaml"
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(project_data, f, allow_unicode=True, sort_keys=False)


def extract_boxes_from_meta(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        for key in ("boxes", "annotations", "labels"):
            v = data.get(key)
            if isinstance(v, list):
                return [x for x in v if isinstance(x, dict)]
    return []


def replace_boxes_in_meta(data: Any, boxes: List[Dict[str, Any]]) -> Any:
    if isinstance(data, list):
        return boxes
    if isinstance(data, dict):
        for key in ("boxes", "annotations", "labels"):
            if isinstance(data.get(key), list):
                data[key] = boxes
                return data
        data["boxes"] = boxes
        return data
    return data
