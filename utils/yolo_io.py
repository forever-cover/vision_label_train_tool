from pathlib import Path
from typing import Any


def image_box_to_yolo_line(
    box: dict[str, Any],
    image_width: int,
    image_height: int,
    class_id: int = 0,
) -> str:
    """
    将像素坐标框转换成 YOLO txt 一行
    box: {"x1":..., "y1":..., "x2":..., "y2":...}
    """
    x1 = box["x1"]
    y1 = box["y1"]
    x2 = box["x2"]
    y2 = box["y2"]

    bw = max(0, x2 - x1)
    bh = max(0, y2 - y1)
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0

    x_center = cx / image_width
    y_center = cy / image_height
    box_width = bw / image_width
    box_height = bh / image_height

    return "{:.0f} {:.6f} {:.6f} {:.6f} {:.6f}".format(
        class_id, x_center, y_center, box_width, box_height
    )


def yolo_line_to_image_box(line: str, image_width: int, image_height: int) -> dict[str, int]:
    """
    将 YOLO txt 一行转换回像素坐标框
    返回：
    {
        "class_id": int,
        "x1": int,
        "y1": int,
        "x2": int,
        "y2": int
    }
    """
    parts = line.strip().split()
    if len(parts) < 5:
        raise ValueError("YOLO 标签格式错误: {}".format(line))

    class_id = int(float(parts[0]))
    x_center = float(parts[1])
    y_center = float(parts[2])
    box_width = float(parts[3])
    box_height = float(parts[4])

    cx = x_center * image_width
    cy = y_center * image_height
    bw = box_width * image_width
    bh = box_height * image_height

    x1 = int(cx - bw / 2.0)
    y1 = int(cy - bh / 2.0)
    x2 = int(cx + bw / 2.0)
    y2 = int(cy + bh / 2.0)

    x1 = max(0, min(x1, image_width - 1))
    y1 = max(0, min(y1, image_height - 1))
    x2 = max(0, min(x2, image_width - 1))
    y2 = max(0, min(y2, image_height - 1))

    return {
        "class_id": class_id,
        "x1": min(x1, x2),
        "y1": min(y1, y2),
        "x2": max(x1, x2),
        "y2": max(y1, y2),
    }


def save_yolo_txt(
    label_path: Path,
    boxes: list[dict[str, Any]],
    image_width: int,
    image_height: int,
) -> None:
    """
    保存当前图片框为 YOLO txt
    """
    label_path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    for box in boxes:
        class_id = int(box.get("class_id", 0))
        line = image_box_to_yolo_line(box, image_width, image_height, class_id)
        lines.append(line)

    with open(label_path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def load_yolo_txt(label_path: Path, image_width: int, image_height: int) -> list[dict[str, int]]:
    """
    读取 YOLO txt 并转成像素坐标框列表
    """
    if not label_path.exists():
        return []

    boxes: list[dict[str, int]] = []
    with open(label_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            box = yolo_line_to_image_box(line, image_width, image_height)
            boxes.append(box)

    return boxes