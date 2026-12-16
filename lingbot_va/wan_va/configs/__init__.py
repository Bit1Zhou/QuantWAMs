# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.

from .va_libero_cfg import va_libero_cfg
from .va_robotwin_cfg import va_robotwin_cfg


VA_CONFIGS = {
    "libero": va_libero_cfg,
    "robotwin": va_robotwin_cfg,
}


__all__ = ["VA_CONFIGS", "va_libero_cfg", "va_robotwin_cfg"]
