# -*- coding: utf-8 -*-
"""
数据制作处理工具函数

功能：
1. 扫描视频 / 图片
2. ROI 文件读写
3. 唯一文件名生成
4. 图片复制到当前项目 images 目录

本文件不依赖 PySide6，可被 Worker 和 Dialog 共同调用。
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2


VIDEO_EXTS = {
    ".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".m4v", ".ts", ".mpg", ".mpeg"
}

IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}


def norm_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def ensure_dir(path: str | Path) -> Path:
    p = norm_path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def scan_files(input_path: str | Path, exts: Sequence[str], recursive: bool = False) -> List[Path]:
    """扫描指定路径下的文件。input_path 可以是单个文件，也可以是目录。"""
    p = norm_path(input_path)
    exts_lower = {e.lower() for e in exts}

    if p.is_file():
        return [p] if p.suffix.lower() in exts_lower else []

    if not p.exists() or not p.is_dir():
        return []

    pattern = "**/*" if recursive else "*"
    files = [x for x in p.glob(pattern) if x.is_file() and x.suffix.lower() in exts_lower]
    return sorted(files, key=lambda x: str(x).lower())


def scan_videos(input_path: str | Path, recursive: bool = False) -> List[Path]:
    return scan_files(input_path, sorted(VIDEO_EXTS), recursive=recursive)


def scan_images(input_path: str | Path, recursive: bool = False) -> List[Path]:
    return scan_files(input_path, sorted(IMAGE_EXTS), recursive=recursive)


def unique_path(path: str | Path) -> Path:
    """如果文件已存在，自动追加 _001、_002。"""
    p = norm_path(path)
    if not p.exists():
        return p

    stem = p.stem
    suffix = p.suffix
    parent = p.parent
    idx = 1
    while True:
        candidate = parent / f"{stem}_{idx:03d}{suffix}"
        if not candidate.exists():
            return candidate
        idx += 1


def safe_stem(name: str) -> str:
    """生成适合做文件名前缀的字符串。"""
    invalid = '<>:"/\\|?*\n\r\t'
    s = ''.join('_' if ch in invalid else ch for ch in name).strip()
    return s or "file"


def imread_unicode(path: str | Path):
    """兼容中文路径读取。"""
    import numpy as np

    p = str(path)
    data = np.fromfile(p, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: str | Path, image, ext: Optional[str] = None, jpg_quality: int = 95) -> bool:
    """兼容中文路径写入。"""
    import numpy as np

    p = Path(path)
    suffix = (ext or p.suffix or ".jpg").lower()
    if not suffix.startswith("."):
        suffix = "." + suffix

    params = []
    if suffix in {".jpg", ".jpeg"}:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_quality)]
    elif suffix == ".png":
        params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]

    ok, buf = cv2.imencode(suffix, image, params)
    if not ok:
        return False
    p.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(p))
    return True


def read_image_size(path: str | Path) -> Optional[Tuple[int, int]]:
    img = imread_unicode(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    return w, h


def save_roi_json(
    roi_path: str | Path,
    image_path: str | Path,
    image_width: int,
    image_height: int,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> Path:
    x1, x2 = sorted([int(x1), int(x2)])
    y1, y2 = sorted([int(y1), int(y2)])
    data = {
        "type": "rect",
        "image_path": str(image_path),
        "image_width": int(image_width),
        "image_height": int(image_height),
        "x1": int(x1),
        "y1": int(y1),
        "x2": int(x2),
        "y2": int(y2),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    p = norm_path(roi_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


def load_roi_json(roi_path: str | Path) -> dict:
    """读取 ROI 文件，并兼容多种常见矩形 ROI JSON 格式。

    当前裁剪模块内部统一使用：
    {
        "type": "rect",
        "image_width": W,
        "image_height": H,
        "x1": x1, "y1": y1, "x2": x2, "y2": y2
    }

    为避免旧版 ROI 文件或手工 ROI 文件报错，这里同时兼容：
    - type: rect / rectangle / Rect / RECT
    - roi_type: rect / rectangle
    - shape: rect / rectangle
    - x, y, w, h
    - left, top, right, bottom
    - bbox: [x1, y1, x2, y2]
    - rect: {x1,y1,x2,y2} 或 {x,y,w,h}
    """
    p = norm_path(roi_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("ROI 文件格式错误：根节点必须是 JSON 对象")

    roi_type = str(
        data.get("type")
        or data.get("roi_type")
        or data.get("shape")
        or data.get("mode")
        or "rect"
    ).strip().lower()

    rect_aliases = {"rect", "rectangle", "box", "bbox"}
    if roi_type not in rect_aliases:
        raise ValueError(f"当前版本只支持矩形 ROI，当前 ROI 类型为：{roi_type}")

    # 兼容 rect 子对象。
    rect_obj = data.get("rect") or data.get("roi")
    if isinstance(rect_obj, dict):
        merged = dict(data)
        merged.update(rect_obj)
        data = merged

    # 兼容 bbox/list 格式。
    bbox = data.get("bbox") or data.get("box")
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        data["x1"], data["y1"], data["x2"], data["y2"] = bbox[:4]

    # 兼容 left/top/right/bottom。
    if all(k in data for k in ("left", "top", "right", "bottom")):
        data["x1"] = data["left"]
        data["y1"] = data["top"]
        data["x2"] = data["right"]
        data["y2"] = data["bottom"]

    # 兼容 x/y/w/h。
    if all(k in data for k in ("x", "y", "w", "h")) and not all(k in data for k in ("x1", "y1", "x2", "y2")):
        x = float(data["x"])
        y = float(data["y"])
        w = float(data["w"])
        h = float(data["h"])
        data["x1"] = x
        data["y1"] = y
        data["x2"] = x + w
        data["y2"] = y + h

    # 兼容 width/height 字段名。
    if "image_width" not in data:
        for key in ("base_width", "width", "img_width", "image_w"):
            if key in data:
                data["image_width"] = data[key]
                break
    if "image_height" not in data:
        for key in ("base_height", "height", "img_height", "image_h"):
            if key in data:
                data["image_height"] = data[key]
                break

    required = ["image_width", "image_height", "x1", "y1", "x2", "y2"]
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError("ROI 文件缺少字段：" + ", ".join(missing))

    # 统一输出格式。
    out = dict(data)
    out["type"] = "rect"
    out["image_width"] = int(round(float(out["image_width"])))
    out["image_height"] = int(round(float(out["image_height"])))
    out["x1"] = int(round(float(out["x1"])))
    out["y1"] = int(round(float(out["y1"])))
    out["x2"] = int(round(float(out["x2"])))
    out["y2"] = int(round(float(out["y2"])))

    x1, y1, x2, y2 = clamp_rect(
        out["x1"], out["y1"], out["x2"], out["y2"], out["image_width"], out["image_height"]
    )
    out["x1"], out["y1"], out["x2"], out["y2"] = x1, y1, x2, y2
    return out


def scale_roi_to_image(roi: dict, image_width: int, image_height: int) -> Tuple[int, int, int, int]:
    src_w = int(roi["image_width"])
    src_h = int(roi["image_height"])
    if src_w <= 0 or src_h <= 0:
        raise ValueError("ROI 原始图像尺寸非法")

    sx = image_width / src_w
    sy = image_height / src_h
    x1 = int(round(float(roi["x1"]) * sx))
    y1 = int(round(float(roi["y1"]) * sy))
    x2 = int(round(float(roi["x2"]) * sx))
    y2 = int(round(float(roi["y2"]) * sy))
    return clamp_rect(x1, y1, x2, y2, image_width, image_height)


def clamp_rect(x1: int, y1: int, x2: int, y2: int, width: int, height: int) -> Tuple[int, int, int, int]:
    x1, x2 = sorted([int(x1), int(x2)])
    y1, y2 = sorted([int(y1), int(y2)])
    x1 = max(0, min(x1, width - 1))
    x2 = max(0, min(x2, width))
    y1 = max(0, min(y1, height - 1))
    y2 = max(0, min(y2, height))
    if x2 <= x1:
        x2 = min(width, x1 + 1)
    if y2 <= y1:
        y2 = min(height, y1 + 1)
    return x1, y1, x2, y2


def copy_images_to_project(image_paths: Iterable[str | Path], project_dir: str | Path) -> int:
    """把处理结果复制到项目 images 目录。返回成功复制数量。"""
    project = norm_path(project_dir)
    image_dir = ensure_dir(project / "images")
    count = 0
    for src in image_paths:
        src_p = norm_path(src)
        if not src_p.exists() or src_p.suffix.lower() not in IMAGE_EXTS:
            continue
        dst = unique_path(image_dir / src_p.name)
        shutil.copy2(str(src_p), str(dst))
        count += 1
    return count


def default_project_roi_path(project_dir: str | Path) -> Path:
    return norm_path(project_dir) / "configs" / "roi.json"
