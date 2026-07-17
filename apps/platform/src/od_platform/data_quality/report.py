#!usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :report.py
# @Project   :XJTU-ODPlatform
# @Function  :质检报告格式化 — 汇总 → 分项 → 详情 → 建议.

from __future__ import annotations

from typing import Any, Dict, List

from od_platform.common.logging_utils import get_logger
from od_platform.common.string_utils import print_table

_log = get_logger(logger_name="od_platform.quality")


def render_report(results: List[Dict[str, Any]], dataset_name: str) -> None:
    """渲染完整质检报告.

    Args:
        results: checks.run_all() 的返回值.
        dataset_name: 数据集名称.
    """
    # ── 头部 ──
    _log.info("=" * 60)
    _log.info(f"  数据质量报告: {dataset_name}")
    _log.info("=" * 60)

    # ── 总分 ──
    passed = sum(1 for r in results if r.get("status") == "pass")
    warned = sum(1 for r in results if r.get("status") == "warn")
    failed = sum(1 for r in results if r.get("status") == "fail")
    total = len(results)

    summary_rows: List[Any] = [
        ("总检查项", str(total)),
        ("通过", str(passed)),
        ("警告", str(warned)),
        ("失败", str(failed)),
    ]
    print_table(summary_rows, title="检查汇总")

    # ── 分项详情 ──
    for r in results:
        _render_one(r)

    # ── 建议 ──
    if failed > 0:
        _log.warning("建议: 存在失败项, 请检查标注数据后重新转换.")
    elif warned > 0:
        _log.warning("建议: 存在警告项, 建议排查后再开始训练.")
    else:
        _log.info("建议: 数据质量良好, 可以开始训练.")


def _render_extras(r: Dict[str, Any]) -> None:
    """渲染数据集概览表格 (pass/fail 都显示)."""
    if "per_split" in r and isinstance(r.get("per_split"), dict):
        first_val = next(iter(r["per_split"].values()), {})
        if isinstance(first_val, dict) and "bboxes" in first_val:
            rows: List[Any] = []
            for role, stats in r["per_split"].items():
                rows.append((f"  [{role}] 图片", str(stats.get("images", 0))))
                rows.append((f"  [{role}] 标注", str(stats.get("labels", 0))))
                rows.append((f"  [{role}] bbox", str(stats.get("bboxes", 0))))
            print_table(rows, title="数据量")


def _render_one(r: Dict[str, Any]) -> None:
    """渲染单条检查结果."""
    name = r.get("name", "?")
    status = r.get("status", "?")
    summary = r.get("summary", "")
    icon = {"pass": "[OK]", "warn": "[!!]", "fail": "[XX]"}.get(status, "[??]")

    if status == "pass":
        _log.info(f"{icon} {name}: {summary}")
        _render_extras(r)
        return

    # 警告/失败: 展开详情
    level = "WARNING" if status == "warn" else "ERROR"
    getattr(_log, level.lower())(f"{'-' * 56}")
    getattr(_log, level.lower())(f"{icon} {name}: {summary}")

    # 空标注列表
    if "empty_labels" in r and r["empty_labels"]:
        items = r["empty_labels"][:10]
        for item in items:
            _log.warning(f"    空标注: {item}")
        if len(r["empty_labels"]) > 10:
            _log.warning(f"    ... 共 {len(r['empty_labels'])} 个")

    # 无效 bbox
    if "invalid_bboxes" in r and r["invalid_bboxes"]:
        items = r["invalid_bboxes"][:10]
        for item in items:
            _log.warning(f"    无效: {item['file']} — {item['reason']}")
        if len(r["invalid_bboxes"]) > 10:
            _log.warning(f"    ... 共 {len(r['invalid_bboxes'])} 个")

    # 孤儿
    for key, label in [("orphan_images", "图片缺标注"), ("orphan_labels", "标注缺图片")]:
        if key in r and r[key]:
            items = r[key][:10]
            for item in items:
                _log.warning(f"    {label}: {item}")
            if len(r[key]) > 10:
                _log.warning(f"    ... 共 {len(r[key])} 个")

    # 重叠
    if "overlaps" in r and r["overlaps"]:
        for item in r["overlaps"][:10]:
            _log.warning(f"    重叠: {item}")

    # 损坏图片
    if "corrupt" in r and r["corrupt"]:
        for item in r["corrupt"][:10]:
            _log.warning(f"    异常: {item}")

    # 分布详情
    if "total" in r and r["total"]:
        dist_rows = [(f"  类别 {k}", str(v)) for k, v in r["total"].items()]
        if dist_rows:
            print_table(dist_rows, title="类别分布")

    # bbox 统计
    if "total_bboxes" in r:
        bbox_rows = [
            ("  bbox 总数", str(r["total_bboxes"])),
            ("  平均宽度", f"{r.get('avg_width', 0):.4f}"),
            ("  平均高度", f"{r.get('avg_height', 0):.4f}"),
            ("  平均宽高比", f"{r.get('avg_ratio', 0):.2f}"),
            ("  极小 bbox 占比", f"{r.get('tiny_bbox_pct', 0):.1f}%"),
        ]
        print_table(bbox_rows, title="bbox 统计")
