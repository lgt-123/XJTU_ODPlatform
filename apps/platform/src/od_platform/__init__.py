"""ODPlatform — 目标检测平台.

模型是可替换的变量，工程链路是稳定的常量.
"""

try:
    from importlib.metadata import PackageNotFoundError, version as _pkg_version
    __version__ = _pkg_version("od-platform")
except (ImportError, PackageNotFoundError):
    try:
        from .common._version import __version__  # type: ignore[no-redef]
    except ImportError:
        from common._version import __version__  # type: ignore[no-redef]
