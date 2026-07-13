"""公共基础层。

被所有业务模块向下依赖, 自身不依赖任何业务模块。

对外暴露:
- log:  开发日志记录函数
- paths 模块: 项目路径常量 (需显式 import)
"""

try:
    from .logging_utils import log
except ImportError:
    import sys as _sys
    from pathlib import Path as _Path
    _pkg = _Path(__file__).resolve().parent.parent  # common/ -> od_platform/
    if str(_pkg) not in _sys.path:
        _sys.path.insert(0, str(_pkg))
    from common.logging_utils import log

__all__ = ["log"]
