from pathlib import Path
from typing import Any
import json


def load_meta(meta_path: str | Path) -> dict[str, Any]:
    meta_path = Path(meta_path)
    if not meta_path.exists():
        return {"boxes": []}

    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f) or {}
        if not isinstance(data, dict):
            return {"boxes": []}
        if "boxes" not in data or not isinstance(data["boxes"], list):
            data["boxes"] = []
        return data
    except Exception:
        return {"boxes": []}


def save_meta(meta_path: str | Path, boxes: list[dict[str, Any]]) -> None:
    meta_path = Path(meta_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    meta_boxes: list[dict[str, Any]] = []
    for box in boxes:
        meta_boxes.append(
            {
                "class_id": int(box.get("class_id", 0)),
                "source": str(box.get("source", "manual") or "manual"),
                "confidence": None if box.get("confidence") is None else float(box.get("confidence")),
            }
        )

    data = {"boxes": meta_boxes}
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def merge_boxes_with_meta(
    boxes: list[dict[str, Any]],
    meta: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    meta = meta or {}
    meta_boxes = meta.get("boxes") or []

    merged: list[dict[str, Any]] = []

    for idx, box in enumerate(boxes):
        box_data = dict(box)
        box_data["source"] = "manual"
        box_data["confidence"] = None

        if idx < len(meta_boxes) and isinstance(meta_boxes[idx], dict):
            item = meta_boxes[idx]
            box_data["source"] = str(item.get("source", "manual") or "manual")
            box_data["confidence"] = None if item.get("confidence") is None else float(item.get("confidence"))

        merged.append(box_data)

    return merged