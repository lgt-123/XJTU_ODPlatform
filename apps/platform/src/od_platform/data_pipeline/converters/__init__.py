"""数据格式转换器集合 — 自动发现.

导入此包时, 自动扫描当前目录下所有 .py 模块并导入,
每个模块内的 @register_converter 装饰器在 import 时触发注册.

添加新格式: 在此目录下新建 .py 文件, 写 @register_converter 的类即可.
不需要改任何其他文件.
"""

import importlib
from pathlib import Path
from typing import Any

from od_platform.common import log

_EXCLUDED = {"__init__"}


def _scan_and_import() -> None:
    """扫描本目录, 自动导入所有非 __init__ 的 .py 模块."""
    here = Path(__file__).resolve().parent
    for py_file in sorted(here.glob("*.py")):
        module_name = py_file.stem
        if module_name in _EXCLUDED:
            continue
        full_name = f"od_platform.data_pipeline.converters.{module_name}"
        try:
            importlib.import_module(full_name)
        except ImportError as e:
            log("转换器模块导入失败", module=module_name, error=str(e))


_scan_and_import()

# ── 提供给类型检查和 IDE 的显式导入 ──
# (运行时已通过 _scan_and_import 自动导入, 这里仅为静态分析)
from od_platform.data_pipeline.converters.coco import (  # noqa: E402,F401
    COCOConverter,
)

__all__: Any = ["COCOConverter"]
