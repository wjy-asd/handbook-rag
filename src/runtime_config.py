"""Runtime configuration with environment-first, portable path handling."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Mapping, Optional

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


class RuntimeConfigurationError(RuntimeError):
    """Raised when an explicitly configured runtime resource is unusable."""


def _load_local_config() -> Mapping[str, Any]:
    configured = os.getenv("RAG_CONFIG_FILE", "").strip()
    path = Path(configured).expanduser() if configured else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.is_file():
        if configured:
            raise RuntimeConfigurationError(f"RAG_CONFIG_FILE does not exist: {path}")
        return {}
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise RuntimeConfigurationError(f"Unable to read runtime config: {path}") from exc
    if not isinstance(value, Mapping):
        raise RuntimeConfigurationError("Runtime config root must be a mapping")
    return value


def get_setting(env_name: str, *config_path: str, default: Any = None) -> Any:
    """Return environment value, then local YAML value, then the default."""
    environment = os.getenv(env_name)
    if environment is not None and environment.strip() != "":
        return environment.strip()
    value: Any = _load_local_config()
    for key in config_path:
        if not isinstance(value, Mapping) or key not in value:
            return default
        value = value[key]
    return default if value in (None, "") else value


def _resolve_path(value: str) -> Path:
    expanded = os.path.expandvars(str(value))
    path = Path(expanded).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def get_poppler_path() -> Optional[str]:
    value = get_setting("RAG_POPPLER_PATH", "ocr", "poppler_path")
    if not value:
        return None
    path = _resolve_path(str(value))
    if not path.is_dir():
        raise RuntimeConfigurationError(
            "Configured Poppler directory does not exist; set RAG_POPPLER_PATH "
            "to the directory containing pdftoppm.exe or add it to PATH"
        )
    if not (path / "pdftoppm.exe").is_file() and not shutil.which("pdftoppm", path=str(path)):
        raise RuntimeConfigurationError(
            "Configured Poppler directory does not contain pdftoppm.exe"
        )
    return str(path)


def get_tesseract_command(required: bool = False) -> Optional[str]:
    value = get_setting("RAG_TESSERACT_CMD", "ocr", "tesseract_cmd")
    if value:
        path = _resolve_path(str(value))
        if path.is_file():
            return str(path)
        discovered = shutil.which(str(value))
        if discovered:
            return discovered
        raise RuntimeConfigurationError(
            "Configured Tesseract executable does not exist; set "
            "RAG_TESSERACT_CMD or add tesseract.exe to PATH"
        )
    discovered = shutil.which("tesseract")
    if discovered:
        return discovered
    if required:
        raise RuntimeConfigurationError(
            "Tesseract is unavailable; install it and set RAG_TESSERACT_CMD "
            "or add tesseract.exe to PATH"
        )
    return None


def get_ocr_device() -> str:
    return str(get_setting("RAG_PADDLE_DEVICE", "ocr", "device", default="cpu"))


def get_paddle_model_directories() -> Optional[dict[str, str]]:
    """Resolve the three PaddleOCR v3 model directories without downloading."""
    root_value = get_setting("RAG_PADDLE_MODEL_ROOT", "ocr", "paddle_model_root")
    root = _resolve_path(str(root_value)) if root_value else None
    specifications = {
        "text_detection_model_dir": (
            "RAG_PADDLE_DET_MODEL_DIR", "paddle_detection_model_dir",
            "PP-OCRv6_medium_det_infer",
        ),
        "text_recognition_model_dir": (
            "RAG_PADDLE_REC_MODEL_DIR", "paddle_recognition_model_dir",
            "PP-OCRv6_medium_rec_infer",
        ),
        "textline_orientation_model_dir": (
            "RAG_PADDLE_TEXTLINE_MODEL_DIR", "paddle_textline_model_dir",
            "PP-LCNet_x1_0_textline_ori_infer",
        ),
    }
    resolved: dict[str, str] = {}
    for argument, (env_name, yaml_name, default_name) in specifications.items():
        value = get_setting(env_name, "ocr", yaml_name)
        if value:
            resolved[argument] = str(_resolve_path(str(value)))
        elif root:
            resolved[argument] = str(root / default_name)
    if not resolved:
        return None
    if len(resolved) != len(specifications):
        missing = sorted(set(specifications) - set(resolved))
        raise RuntimeConfigurationError(
            f"Incomplete PaddleOCR model configuration; missing: {missing}"
        )
    missing_paths = [name for name, path in resolved.items() if not Path(path).is_dir()]
    if missing_paths:
        raise RuntimeConfigurationError(
            f"Configured PaddleOCR model directories do not exist: {missing_paths}"
        )
    return resolved
