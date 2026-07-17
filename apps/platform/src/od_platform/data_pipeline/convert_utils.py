#!usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :convert_utils.py
# @Project   :XJTU-ODPlatform
# @Function  :数据集转换调度层 — 遍历注册表 → 检测 → 委托转换器 → 打印结果.

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional, Tuple

from od_platform.common import log
from od_platform.common.logging_utils import get_logger
from od_platform.common.paths import PROCESS_DATA_DIR, RANDOM_SEED, RAW_DATA_DIR
from od_platform.common.string_utils import print_table
from od_platform.data_pipeline.converters import (  # noqa: F401 触发转换器注册
    COCOConverter,
)
from od_platform.data_pipeline.registry import get_converter, list_converters

_console = get_logger(logger_name="od_platform.pipeline")


def convert_dataset(
    raw_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    split_ratio: Tuple[float, float, float] = (0.7, 0.2, 0.1),
    copy_images: bool = True,
    dry_run: bool = False,
) -> None:
    """自动发现数据集 → 匹配注册表 → 委托转换器执行."""
    if raw_dir is None:
        raw_dir = RAW_DATA_DIR
    if output_dir is None:
        output_dir = PROCESS_DATA_DIR

    converters = list_converters()
    log("数据集转换开始", raw=str(raw_dir), output=str(output_dir),
        converters=converters)

    if not converters:
        _console.warning("无已注册的数据格式转换器.")
        return

    random.seed(RANDOM_SEED)
    total = 0

    for conv_name in converters:
        conv_cls = get_converter(conv_name)
        if conv_cls is None:
            continue

        converter = conv_cls()
        datasets = converter.detect(raw_dir)

        if not datasets:
            continue

        for ds_info in datasets:
            total += 1
            name = ds_info["name"]
            images_dir: Path = ds_info["images_dir"]
            summary = converter.summarize(ds_info)

            _console.info("=" * 60)
            _console.info(f"  数据集: {name}")
            _console.info(f"  格式:    {conv_name.upper()}")
            _console.info(f"  图片:    {images_dir}")
            _console.info(f"  标注:    {summary['annot_count']} 个文件")

            if summary["categories"]:
                _console.info(f"  类别 ({len(summary['categories'])} 个):")
                for cat in summary["categories"]:
                    _console.info(f"    {cat['id']}: {cat['name']}")

            if summary["presplit"] and summary["presplit_detail"]:
                _console.info("  [自动检测] 标注文件已预分割:")
                for role, fname, cnt in summary["presplit_detail"]:
                    _console.info(f"    {role:>6}: {fname} ({cnt} images)")
            elif summary["presplit"] is False:
                _console.info("  [自动划分] 按比例随机划分 train/val/test")

            stats = converter.convert(
                ds_info, output_dir, split_ratio, copy_images, dry_run)
            print_table(stats, title="转换结果")
            _console.info(f"  输出: {output_dir / name}")

    if total == 0:
        log("未检测到可转换的数据集")
        _console.warning("未检测到可转换的数据集.")
        _console.info(f"  已注册转换器: {', '.join(converters)}")
    else:
        log("数据集转换完成", datasets=total)

    _console.info("=" * 60)
    _console.info(f"  全部完成! ({total} 个数据集)")
    _console.info("=" * 60)
