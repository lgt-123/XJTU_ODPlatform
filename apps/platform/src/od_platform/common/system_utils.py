#!usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :system_utils.py
# @Time      :2026/7/14
# @Author    :雨霓同学
# @Project   :XJTU-ODPlatform
# @Function  :环境快照 — 采集 OS / Python / CUDA / 依赖版本.

import platform as _platform
import sys as _sys
from pathlib import Path as _Path
from typing import Any, Dict

try:
    from .logging_utils import get_logger, log
except ImportError:
    _pkg = _Path(__file__).resolve().parent.parent
    if str(_pkg) not in _sys.path:
        _sys.path.insert(0, str(_pkg))
    from common.logging_utils import get_logger, log  # type: ignore[import-not-found]


def get_system_info() -> Dict[str, Any]:
    """采集运行时环境快照."""
    info: Dict[str, Any] = {
        "os": f"{_platform.system()} {_platform.release()}",
        "python": _sys.version.split()[0],
        "cuda_available": False,
        "cuda_version": None,
        "gpu_name": None,
    }
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        if info["cuda_available"]:
            info["cuda_version"] = torch.version.cuda
            info["gpu_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def print_system_info() -> None:
    """格式化打印运行时环境快照 (通过统一日志系统输出)."""
    info = get_system_info()
    pkgs = _collect_package_versions()
    _console = get_logger(logger_name="od_platform.sysinfo")

    _console.info("=" * 60)
    _console.info("  System Environment Snapshot")
    _console.info("=" * 60)
    _console.info(f"  OS            : {info['os']}")
    _console.info(f"  Python        : {info['python']}")
    cuda = f"{info['cuda_version']} (GPU: {info['gpu_name']})" if info["cuda_available"] else "不可用"
    _console.info(f"  CUDA          : {cuda}")
    _console.info(f"  {'─' * 56}")
    for name, version in pkgs.items():
        _console.info(f"  {name:<20}: {version}")
    _console.info("=" * 60)

    log("环境快照采集完成", os=info["os"], python=info["python"])


def _collect_package_versions() -> Dict[str, str]:
    """采集核心依赖版本号, 缺失的标记为 'N/A'."""
    targets = [
        ("torch", "torch"), ("ultralytics", "ultralytics"),
        ("numpy", "numpy"), ("opencv-python", "cv2"),
        ("pandas", "pandas"), ("matplotlib", "matplotlib"),
        ("pyyaml", "yaml"), ("typer", "typer"),
    ]
    versions: Dict[str, str] = {}
    for name, import_name in targets:
        try:
            mod = __import__(import_name)
            versions[name] = getattr(mod, "__version__", "?")
        except ImportError:
            versions[name] = "N/A"
    return versions


# ============================================================
# 模块自测
# ============================================================
if __name__ == "__main__":
    print_system_info()
