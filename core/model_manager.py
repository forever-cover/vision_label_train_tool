from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import json
import re
import shutil

from utils.yaml_io import save_yaml


class ModelManager:
    @staticmethod
    def _project_root(project_data: dict[str, Any]) -> Path:
        return Path(project_data["project_root"])

    @staticmethod
    def _models_dir(project_data: dict[str, Any]) -> Path:
        project_root = ModelManager._project_root(project_data)
        models_dir = project_root / project_data.get("models_dir", "models")
        models_dir.mkdir(parents=True, exist_ok=True)
        return models_dir

    @staticmethod
    def _runs_dir(project_data: dict[str, Any]) -> Path:
        project_root = ModelManager._project_root(project_data)
        runs_dir = project_root / project_data.get("runs_dir", "runs")
        runs_dir.mkdir(parents=True, exist_ok=True)
        return runs_dir

    @staticmethod
    def _project_yaml_path(project_data: dict[str, Any]) -> Path:
        return ModelManager._project_root(project_data) / "project.yaml"

    @staticmethod
    def get_current_best_model(project_data: dict[str, Any]) -> str:
        training_state = project_data.get("training_state") or {}
        model_path = str(training_state.get("current_best_model", "") or "").strip()
        if model_path and Path(model_path).exists():
            return model_path
        return ""

    @staticmethod
    def get_last_checkpoint(project_data: dict[str, Any]) -> str:
        training_state = project_data.get("training_state") or {}
        model_path = str(training_state.get("last_checkpoint", "") or "").strip()
        if model_path and Path(model_path).exists():
            return model_path
        return ""

    @staticmethod
    def _get_next_best_version(models_dir: Path) -> int:
        max_version = 0
        pattern = re.compile(r"^bestV(\d+)\.pt$", re.IGNORECASE)

        for path in models_dir.iterdir():
            if not path.is_file():
                continue
            match = pattern.match(path.name)
            if match:
                version = int(match.group(1))
                if version > max_version:
                    max_version = version

        return max_version + 1

    @staticmethod
    def _load_train_history(models_dir: Path) -> list[dict[str, Any]]:
        history_path = models_dir / "train_history.json"
        if not history_path.exists():
            return []

        try:
            with open(history_path, "r", encoding="utf-8") as f:
                history = json.load(f) or []
            if isinstance(history, list):
                return [item for item in history if isinstance(item, dict)]
        except Exception:
            pass
        return []

    @staticmethod
    def _find_synced_history_for_run(models_dir: Path, run_dir: Path) -> dict[str, Any] | None:
        """
        判断某个 run_dir 是否已经同步过。
        作用：避免同一个 runs/xxx/weights/best.pt 被重复复制成 bestV1、bestV2、bestV3。
        """
        run_dir_str = str(run_dir.resolve())
        history = ModelManager._load_train_history(models_dir)

        for item in reversed(history):
            old_run_dir = str(item.get("run_dir", "") or "").strip()
            if not old_run_dir:
                continue

            try:
                old_run_dir_str = str(Path(old_run_dir).resolve())
            except Exception:
                old_run_dir_str = old_run_dir

            if old_run_dir_str != run_dir_str:
                continue

            versioned = str(item.get("best_model_versioned", "") or "").strip()
            if versioned and Path(versioned).exists():
                return item

        return None

    @staticmethod
    def list_available_models(project_data: dict[str, Any]) -> list[dict[str, str]]:
        """
        返回当前项目可用于预标注/训练的模型列表：
        - best_current.pt
        - bestV*.pt
        - last_train.pt
        - models 目录下任意其他 .pt
        - train_config.model 如果是外部路径且存在
        """
        models_dir = ModelManager._models_dir(project_data)
        items: list[dict[str, str]] = []
        added: set[str] = set()

        def add_model(path: Path, label: str):
            real = str(path.resolve())
            if not path.exists():
                return
            if path.suffix.lower() != ".pt":
                return
            if real in added:
                return
            items.append(
                {
                    "label": label,
                    "path": real,
                    "name": path.name,
                }
            )
            added.add(real)

        best_current = models_dir / "best_current.pt"
        if best_current.exists():
            add_model(best_current, f"当前最佳模型 | {best_current.name}")

        versioned_models = sorted(
            [p for p in models_dir.glob("bestV*.pt") if p.is_file()],
            key=lambda p: p.name.lower(),
        )
        for p in versioned_models:
            add_model(p, f"版本模型 | {p.name}")

        last_train = models_dir / "last_train.pt"
        if last_train.exists():
            add_model(last_train, f"最近断点 | {last_train.name}")

        all_pt_files = sorted(
            [p for p in models_dir.rglob("*.pt") if p.is_file()],
            key=lambda p: str(p).lower(),
        )
        for p in all_pt_files:
            if p.name in {"best_current.pt", "last_train.pt"}:
                continue
            if re.match(r"^bestV\d+\.pt$", p.name, flags=re.IGNORECASE):
                continue
            rel = p.relative_to(models_dir)
            add_model(p, f"项目自定义模型 | {rel}")

        train_cfg = project_data.get("train_config") or {}
        base_model = str(train_cfg.get("model", "") or "").strip()
        if base_model:
            base_model_path = Path(base_model)
            if base_model_path.exists() and base_model_path.is_file() and base_model_path.suffix.lower() == ".pt":
                add_model(base_model_path, f"外部基础模型 | {base_model_path.name}")

        return items

    @staticmethod
    def import_external_model(
        project_data: dict[str, Any],
        model_path: str | Path,
        copy_into_project: bool = True,
        set_as_current_best: bool = True,
    ) -> dict[str, Any]:
        """
        导入外部模型到当前项目：
        - 可复制到 models/custom/
        - 可直接设为 current_best_model
        """
        src = Path(model_path)
        if not src.exists():
            raise FileNotFoundError(f"模型不存在: {src}")
        if not src.is_file():
            raise ValueError(f"不是有效模型文件: {src}")
        if src.suffix.lower() != ".pt":
            raise ValueError(f"只支持 .pt 模型文件: {src}")

        models_dir = ModelManager._models_dir(project_data)
        custom_dir = models_dir / "custom"
        custom_dir.mkdir(parents=True, exist_ok=True)

        if copy_into_project:
            dst = custom_dir / src.name
            if dst.exists():
                stem = dst.stem
                suffix = dst.suffix
                idx = 1
                while True:
                    candidate = custom_dir / f"{stem}_{idx}{suffix}"
                    if not candidate.exists():
                        dst = candidate
                        break
                    idx += 1
            shutil.copy2(src, dst)
            final_path = dst.resolve()
        else:
            final_path = src.resolve()

        training_state = project_data.setdefault("training_state", {})
        if set_as_current_best:
            training_state["current_best_model"] = str(final_path)
            training_state["current_best_model_versioned"] = str(final_path)
            training_state["current_best_version"] = "external"
            training_state.setdefault("auto_use_current_best", True)

        save_yaml(project_data, ModelManager._project_yaml_path(project_data))

        return {
            "ok": True,
            "model_path": str(final_path),
            "set_as_current_best": set_as_current_best,
            "message": "外部模型已导入到当前项目",
        }

    @staticmethod
    def _append_history(
        project_data: dict[str, Any],
        run_dir: Path,
        best_versioned_path: Path,
        best_current_path: Path,
        last_dst: Path | None,
        version_index: int,
    ) -> None:
        models_dir = ModelManager._models_dir(project_data)
        history_path = models_dir / "train_history.json"

        history: list[dict[str, Any]] = ModelManager._load_train_history(models_dir)

        source_best_path = Path(run_dir) / "weights" / "best.pt"
        source_best_mtime = source_best_path.stat().st_mtime if source_best_path.exists() else None
        source_best_size = source_best_path.stat().st_size if source_best_path.exists() else None

        history.append(
            {
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "version": f"V{version_index}",
                "run_dir": str(Path(run_dir).resolve()),
                "best_model_versioned": str(best_versioned_path.resolve()),
                "best_model_current": str(best_current_path.resolve()),
                "last_checkpoint": str(last_dst.resolve()) if last_dst else "",
                "source_best_path": str(source_best_path.resolve()) if source_best_path.exists() else "",
                "source_best_mtime": source_best_mtime,
                "source_best_size": source_best_size,
            }
        )

        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

    @staticmethod
    def sync_run_outputs_to_project(project_data: dict[str, Any], run_dir: str | Path) -> dict[str, Any]:
        run_dir = Path(run_dir)
        weights_dir = run_dir / "weights"
        best_path = weights_dir / "best.pt"
        last_path = weights_dir / "last.pt"

        if not best_path.exists():
            return {
                "updated": False,
                "best_model": "",
                "best_model_versioned": "",
                "last_checkpoint": "",
                "message": f"未找到 best.pt: {best_path}",
            }

        models_dir = ModelManager._models_dir(project_data)
        run_dir = run_dir.resolve()

        synced_item = ModelManager._find_synced_history_for_run(models_dir, run_dir)
        if synced_item is not None:
            best_versioned_path = Path(str(synced_item.get("best_model_versioned", "")))
            best_current_dst = models_dir / "best_current.pt"
            last_dst = models_dir / "last_train.pt"

            if best_versioned_path.exists():
                shutil.copy2(best_versioned_path, best_current_dst)

            last_from_history = str(synced_item.get("last_checkpoint", "") or "").strip()
            last_dst_str = ""
            if last_from_history and Path(last_from_history).exists():
                if Path(last_from_history).resolve() != last_dst.resolve():
                    shutil.copy2(last_from_history, last_dst)
                last_dst_str = str(last_dst.resolve())
            elif last_path.exists():
                shutil.copy2(last_path, last_dst)
                last_dst_str = str(last_dst.resolve())

            training_state = project_data.setdefault("training_state", {})
            version_text = str(synced_item.get("version", "") or "").strip()
            training_state["current_best_model"] = str(best_current_dst.resolve())
            training_state["current_best_model_versioned"] = str(best_versioned_path.resolve())
            training_state["current_best_version"] = version_text
            training_state["last_checkpoint"] = last_dst_str
            training_state.setdefault("auto_use_current_best", True)
            save_yaml(project_data, ModelManager._project_yaml_path(project_data))

            return {
                "updated": True,
                "already_synced": True,
                "best_model": str(best_current_dst.resolve()),
                "best_model_versioned": str(best_versioned_path.resolve()),
                "best_version": version_text,
                "last_checkpoint": last_dst_str,
                "message": f"该训练结果已同步过，本次不再生成新的 bestV，沿用版本: {best_versioned_path.name}",
            }

        version_index = ModelManager._get_next_best_version(models_dir)
        best_versioned_dst = models_dir / f"bestV{version_index}.pt"
        best_current_dst = models_dir / "best_current.pt"
        last_dst = models_dir / "last_train.pt"

        shutil.copy2(best_path, best_versioned_dst)
        shutil.copy2(best_path, best_current_dst)

        if last_path.exists():
            shutil.copy2(last_path, last_dst)
            last_dst_str = str(last_dst.resolve())
        else:
            last_dst_str = ""

        training_state = project_data.setdefault("training_state", {})
        training_state["current_best_model"] = str(best_current_dst.resolve())
        training_state["current_best_model_versioned"] = str(best_versioned_dst.resolve())
        training_state["current_best_version"] = f"V{version_index}"
        training_state["last_checkpoint"] = last_dst_str
        training_state.setdefault("auto_use_current_best", True)

        save_yaml(project_data, ModelManager._project_yaml_path(project_data))

        ModelManager._append_history(
            project_data=project_data,
            run_dir=run_dir,
            best_versioned_path=best_versioned_dst,
            best_current_path=best_current_dst,
            last_dst=last_dst if last_path.exists() else None,
            version_index=version_index,
        )

        return {
            "updated": True,
            "best_model": str(best_current_dst.resolve()),
            "best_model_versioned": str(best_versioned_dst.resolve()),
            "best_version": f"V{version_index}",
            "last_checkpoint": last_dst_str,
            "message": f"已同步训练结果到项目 models 目录，版本: bestV{version_index}.pt",
        }

    @staticmethod
    def sync_latest_from_runs(project_data: dict[str, Any]) -> dict[str, Any]:
        runs_dir = ModelManager._runs_dir(project_data)
        if not runs_dir.exists():
            return {
                "updated": False,
                "best_model": "",
                "best_model_versioned": "",
                "last_checkpoint": "",
                "message": "runs 目录不存在",
            }

        best_candidates = list(runs_dir.glob("*/weights/best.pt"))
        if not best_candidates:
            return {
                "updated": False,
                "best_model": "",
                "best_model_versioned": "",
                "last_checkpoint": "",
                "message": "runs 目录中未找到训练结果",
            }

        latest_best = max(best_candidates, key=lambda p: p.stat().st_mtime)
        run_dir = latest_best.parent.parent
        return ModelManager.sync_run_outputs_to_project(project_data, run_dir)