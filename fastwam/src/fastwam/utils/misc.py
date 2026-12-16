"""Release-local work-directory state used by dataset calibration."""

from __future__ import annotations

import os
from pathlib import Path


_WORK_DIR: str | None = None
_DEFAULT_WORK_DIR = "./runs/"


def register_work_dir(path: str | os.PathLike | None) -> None:
    global _WORK_DIR
    _WORK_DIR = None if path is None else str(path)
    if path is not None:
        Path(path).mkdir(parents=True, exist_ok=True)


def get_work_dir() -> str:
    return _DEFAULT_WORK_DIR if _WORK_DIR is None else _WORK_DIR


__all__ = ["get_work_dir", "register_work_dir"]
