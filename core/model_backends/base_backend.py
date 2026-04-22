from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseDetectionBackend(ABC):
    def __init__(self, model_path: str | Path, class_names: list[str] | None = None) -> None:
        self.model_path = str(model_path)
        self.class_names = class_names or []
        self.model: Any = None
        self.loaded = False

    @abstractmethod
    def load(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def predict(
        self,
        image_path: str | Path,
        conf: float = 0.25,
        iou: float = 0.45,
    ) -> list[dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def get_model_info(self) -> dict[str, Any]:
        raise NotImplementedError

    def ensure_loaded(self) -> None:
        if not self.loaded:
            self.load()
