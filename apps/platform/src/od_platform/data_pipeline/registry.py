#!usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :registry.py
# @Project   :XJTU-ODPlatform
# @Function  :数据格式转换器注册表 — 装饰器自动注册 + 基类约束.

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from od_platform.common import log
from od_platform.common.performance_utils import time_it

# ── 全局注册表 ──
_converters: Dict[str, type] = {}


def register_converter(name: str):
    """装饰器: 将转换器类注册到全局注册表.

    装饰器触发时自动记录一条日志.

    Usage:
        @register_converter("coco")
        class COCOConverter(BaseConverter):
            ...
    """

    def decorator(cls: type) -> type:
        _converters[name] = cls
        log("注册转换器", name=name, class_name=cls.__name__)
        return cls

    return decorator


def list_converters() -> List[str]:
    """返回已注册的转换器名称列表."""
    return sorted(_converters.keys())


def get_converter(name: str) -> Optional[type]:
    """按名称获取注册的转换器类."""
    return _converters.get(name)


def iter_converters(self=None):  # noqa: ARG004
    """遍历所有已注册的转换器 (name, class)."""
    for name, converter_cls in sorted(_converters.items()):
        yield name, converter_cls


# ── 抽象基类 ──

class BaseConverter(ABC):
    """数据格式转换器基类.

    子类必须实现:
      - name   → str: 转换器名称
      - detect → 检测是否能处理该数据集
      - convert → 执行格式转换
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """转换器名称, 如 'coco'."""

    @abstractmethod
    def detect(self, raw_dir: Path) -> Optional[List[Dict[str, Any]]]:
        """扫描 raw_dir, 返回数据集元信息列表.

        Returns:
            None         → 未检测到可处理的数据
            [{...}, ...] → 每个 dict 含: name, images_dir, annotations 等
        """

    @time_it
    def convert(
        self, ds_info: Dict[str, Any], output_dir: Path,
        split_ratio: Tuple[float, float, float],
        copy_images: bool, dry_run: bool,
    ) -> List[Tuple[str, str]]:
        """执行转换, 返回统计列表 [(label, value), ...].

        基类自动记录耗时 (通过 @time_it 装饰器).
        """
        return self._convert(ds_info, output_dir, split_ratio, copy_images, dry_run)

    @abstractmethod
    def _convert(
        self, ds_info: Dict[str, Any], output_dir: Path,
        split_ratio: Tuple[float, float, float],
        copy_images: bool, dry_run: bool,
    ) -> List[Tuple[str, str]]:
        """子类实现具体的转换逻辑."""

    def summarize(self, ds_info: Dict[str, Any]) -> Dict[str, Any]:  # noqa: ARG002
        """返回数据集摘要信息 (供调度层显示).

        子类可以重写以提供格式特定的摘要. 返回:
          - annot_count: int   标注文件数量
          - categories: list   [{"id": 0, "name": "..."}, ...]
          - presplit: bool|None   是否有预分割 (None=不适用)
          - presplit_detail: list|None  [(role, filename, count), ...]
        """
        return {
            "annot_count": 0,
            "categories": [],
            "presplit": None,
            "presplit_detail": None,
        }
