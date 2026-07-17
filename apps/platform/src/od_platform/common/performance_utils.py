#!usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :performance_utils.py
# @Time      :2026/7/14
# @Author    :雨霓同学
# @Project   :XJTU-ODPlatform
# @Function  :性能测量 — @time_it 计时装饰器, 不侵入函数签名.

import sys as _sys
import time as _time
from functools import wraps as _wraps
from pathlib import Path as _Path
from typing import Any, Callable

try:
    from .logging_utils import log
except ImportError:
    _pkg = _Path(__file__).resolve().parent.parent
    if str(_pkg) not in _sys.path:
        _sys.path.insert(0, str(_pkg))
    from common.logging_utils import log  # type: ignore[import-not-found]


def time_it(func: Callable[..., Any]) -> Callable[..., Any]:
    """装饰器: 记录函数执行耗时, 不侵入签名和返回值.

    耗时通过 log() 写入 JSONL + .log + 终端.
    """

    @_wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = _time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = _time.perf_counter() - start
        log(f"{func.__name__} 执行耗时", seconds=f"{elapsed:.3f}")
        return result

    return wrapper


# ============================================================
# 模块自测
# ============================================================
if __name__ == "__main__":

    @time_it
    def _demo() -> str:
        _time.sleep(0.03)
        return "done"

    _demo()
    log(">>> @time_it OK")
