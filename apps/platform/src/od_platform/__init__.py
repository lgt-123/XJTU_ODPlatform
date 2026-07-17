"""ODPlatform — 目标检测平台。

模型是可替换的变量，工程链路是稳定的常量。
"""

try:
    from importlib.metadata import PackageNotFoundError, version as _pkg_version

    __version__ = _pkg_version("od-platform")
except (ImportError, PackageNotFoundError):
    try:
        from .common._version import __version__  # type: ignore[no-redef]
    except ImportError:
        import sys as _sys
        from pathlib import Path as _Path

        _src = _Path(__file__).resolve().parent.parent
        if str(_src) not in _sys.path:
            _sys.path.insert(0, str(_src))
        from od_platform.common._version import __version__  # type: ignore[no-redef]
