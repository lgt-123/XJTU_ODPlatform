#!usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :runner.py
# @Project   :XJTU-ODPlatform
# @Function  :质检编排器 — 对 processed 数据集依次执行所有检查.

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from od_platform.common import log
from od_platform.common.logging_utils import get_logger
from od_platform.common.paths import PROCESS_DATA_DIR
from od_platform.common.performance_utils import time_it
from od_platform.data_quality.checks import (
    check_annotations,
    check_bbox_statistics,
    check_class_distribution,
    check_dataset_info,
    check_image_integrity,
    check_pairing,
    check_split_integrity,
)
from od_platform.data_quality.report import render_report

_log = get_logger(logger_name="od_platform.quality")


@time_it
def run_all_checks(dataset_dir: Path) -> List[Dict[str, Any]]:
    """对单个数据集执行全部质检.

    Returns:
        [{name, status, summary, ...}, ...]
    """
    log("质检开始", dataset=str(dataset_dir))
    results = [
        check_dataset_info(dataset_dir),
        check_annotations(dataset_dir),
        check_pairing(dataset_dir),
        check_split_integrity(dataset_dir),
        check_class_distribution(dataset_dir),
        check_bbox_statistics(dataset_dir),
        check_image_integrity(dataset_dir, sample=100),
    ]
    log("质检完成", dataset=str(dataset_dir))
    return results


def quality_check(
    dataset_name: Optional[str] = None,
    processed_dir: Optional[Path] = None,
    json_output: bool = False,
) -> None:
    """主入口: 遍历 processed 目录, 对数据集执行质检.

    Args:
        dataset_name: 指定数据集名 (None = 全部).
        processed_dir: processed 目录, 默认 data/processed.
        json_output:   额外输出 JSON 文件到 data/quality_reports/.
    """
    if processed_dir is None:
        processed_dir = PROCESS_DATA_DIR

    if not processed_dir.exists():
        _log.warning(f"processed 目录不存在: {processed_dir}")
        return

    # 找到所有数据集 (有 data.yaml 的目录)
    datasets: List[Path] = []
    for d in sorted(processed_dir.iterdir()):
        if d.is_dir() and (d / "data.yaml").exists():
            if dataset_name and d.name != dataset_name:
                continue
            datasets.append(d)

    if not datasets:
        _log.warning("未发现已处理的数据集 (缺少 data.yaml)")
        return

    for ds_dir in datasets:
        results = run_all_checks(ds_dir)
        render_report(results, ds_dir.name)
        if json_output:
            _export_json(results, ds_dir)


def _export_json(results: List[Dict[str, Any]], dataset_dir: Path) -> Path:
    """将质检结果导出为 JSON, 保存到 data/quality_reports/.

    格式设计为 LLM 友好: 每个检查项含 name/status/summary/data.
    """
    passed = sum(1 for r in results if r.get("status") == "pass")
    warned = sum(1 for r in results if r.get("status") == "warn")
    failed = sum(1 for r in results if r.get("status") == "fail")

    # 清洗: 移除不可序列化的大列表 (保留前 20 条样本)
    clean: List[Dict[str, Any]] = []
    for r in results:
        item: Dict[str, Any] = {
            "name": r.get("name", ""),
            "status": r.get("status", ""),
            "summary": r.get("summary", ""),
        }
        for k, v in r.items():
            if k in ("name", "status", "summary"):
                continue
            if isinstance(v, list) and len(v) > 20:
                item[k] = v[:20]
                item[f"{k}_total"] = len(v)
            elif isinstance(v, dict):
                item[k] = {str(k2): v2 for k2, v2 in v.items()}
            else:
                item[k] = v
        clean.append(item)

    report = {
        "metadata": {
            "dataset": dataset_dir.name,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "analyzer": "odp-quality",
            "path": str(dataset_dir.resolve()),
        },
        "summary": {
            "total": len(results),
            "pass": passed,
            "warn": warned,
            "fail": failed,
        },
        "checks": clean,
    }

    out_dir = dataset_dir.parent.parent / "quality_reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{dataset_dir.name}.json"
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _log.info(f"JSON 报告已导出: {out_path}")
    return out_path


def _scan_datasets(processed_dir: Path) -> List[str]:
    """返回可用数据集名称列表."""
    if not processed_dir.exists():
        return []
    return sorted(
        d.name for d in processed_dir.iterdir()
        if d.is_dir() and (d / "data.yaml").exists()
    )
