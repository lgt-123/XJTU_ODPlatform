#!usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :string_utils.py
# @Time      :2026/7/13
# @Author    :雨霓同学
# @Project   :XJTU-ODPlatform
# @Function  :字符串工具集 — 表格对齐, 全部通过 logger 输出.

import logging
from typing import Any, Dict, List, Optional

_log = logging.getLogger("od_platform")


def print_table(
    rows: List[Any],
    title: str = "",
    col_width: int = 28,
    align: str = "<",
) -> None:
    """对齐打印表格 (过 logger, 利用定宽前缀保证列对齐).

    Args:
        rows:  [(key, value), ...] 格式.
        title: 可选标题.
        col_width: 列宽.
        align: 对齐方式 ('<' / '>' / '^').
    """
    if title:
        _log.info(title)
    fmt = f"{{:{align}{col_width}}} {{}}"
    for row in rows:
        if isinstance(row, tuple) and len(row) == 2:
            _log.info(fmt.format(f"{row[0]}:", row[1]))
        else:
            _log.info(str(row))


def format_table_row(
    columns: List[str],
    widths: List[int],
    aligns: List[str],
    pad: str = " ",
) -> str:
    """按列宽+对齐格式化一行, 返回字符串."""
    parts: List[str] = []
    for col, width, align in zip(columns, widths, aligns):
        parts.append(f"{col:{align}{width}}")
    return pad.join(parts)


def format_table_separator(widths: List[int], char: str = "-", pad: str = " ") -> str:
    """生成表格分隔线字符串."""
    return pad.join(char * w for w in widths)
