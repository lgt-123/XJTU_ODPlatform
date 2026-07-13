"""ODPlatform — 目标检测平台。

模型是可替换的变量，工程链路是稳定的常量。
"""

try:
    from .common._version import __version__
except ImportError:
    import sys as _sys
    from pathlib import Path as _Path
    _src = _Path(__file__).resolve().parent.parent  # od_platform/ -> src/
    if str(_src) not in _sys.path:
        _sys.path.insert(0, str(_src))
    from od_platform.common._version import __version__
