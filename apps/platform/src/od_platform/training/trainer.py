#!usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :trainer.py
# @Project   :XJTU-ODPlatform
# @Function  :训练编排器 — 配置 → YOLO 训练 → 评估 → 日志.

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from ultralytics import YOLO

from od_platform.common import log
from od_platform.common.logging_utils import get_logger
from od_platform.common.paths import MODELS_DIR, PRETRAINED_MODELS_DIR, RUNS_DIR
from od_platform.common.performance_utils import time_it
from od_platform.training.config import TrainingConfig, config_to_train_kwargs

_log = get_logger(logger_name="od_platform.train")


@time_it
def train(config: Optional[TrainingConfig] = None, **overrides: Any) -> Path:
    """执行 YOLO 训练, 返回 best.pt 路径.

    Args:
        config:   TrainingConfig 对象.
        **overrides: 覆盖 config 中的任意参数 (如 epochs=50).

    Returns:
        best.pt 的完整路径.
    """
    if config is None:
        config = TrainingConfig(data="")

    # 应用覆盖
    for k, v in overrides.items():
        if hasattr(config, k):
            setattr(config, k, v)

    # 自动选择预训练权重
    if config.model is None:
        config.model = _find_pretrained()

    _log.info("=" * 60)
    _log.info("  训练配置")
    _log.info("=" * 60)
    _log.info(f"  数据集:          {config.data}")
    _log.info(f"  预训练权重:      {config.model}")
    _log.info(f"  图像尺寸:        {config.imgsz}")
    _log.info(f"  批次大小:        {config.batch}")
    _log.info(f"  训练轮数:        {config.epochs}")
    _log.info(f"  设备:            {config.device}")
    _log.info(f"  学习率:          {config.lr0} -> {config.lr0 * config.lrf:.6f}")
    _log.info("=" * 60)

    # 锁定 CWD + 禁止 ultralytics 自动下载
    import os as _os
    _cwd = _os.getcwd()
    from od_platform.common.paths import ROOT_DIR, PRETRAINED_MODELS_DIR
    _os.chdir(str(ROOT_DIR))
    _os.environ["YOLO_VERBOSE"] = "false"
    try:
        from ultralytics import settings as _ultra_settings
        _ultra_settings.update({"weights_dir": str(PRETRAINED_MODELS_DIR)})
    except Exception:
        pass

    # 加载模型
    if config.resume:
        _log.info(f"从 {config.model} 恢复训练")
        model = YOLO(config.model)
    else:
        _log.info(f"加载预训练权重: {config.model}")
        model = YOLO(config.model)

    # 构建 ultralytics 参数
    kwargs = config_to_train_kwargs(config)

    # 将日志重定向到我们的系统
    log("训练开始", data=config.data, model=str(config.model),
        epochs=config.epochs, imgsz=config.imgsz)

    try:
        results = model.train(**kwargs)
    except Exception as e:
        _log.error(f"训练异常: {e}")
        log("训练失败", error=str(e))
        raise
    finally:
        # 清理: ultralytics 可能下载模型到 ROOT_DIR, 移到 pretrained/
        for _pt in ROOT_DIR.glob("*.pt"):
            _dst = PRETRAINED_MODELS_DIR / _pt.name
            if not _dst.exists():
                import shutil
                shutil.move(str(_pt), str(_dst))
                _log.info(f"已移动 {_pt.name} -> models/pretrained/")
        _os.chdir(_cwd)

    # 找到 best.pt
    exp_dir = _find_latest_exp()
    best_path = exp_dir / "weights" / "best.pt" if exp_dir else Path(".")

    # 收集指标
    metrics = _collect_metrics(exp_dir) if exp_dir else {}

    _log.info("=" * 60)
    _log.info("  训练完成")
    _log.info("=" * 60)
    if metrics:
        _log.info(f"  mAP50:       {metrics.get('mAP50', 'N/A')}")
        _log.info(f"  mAP50-95:    {metrics.get('mAP50-95', 'N/A')}")
        _log.info(f"  Precision:   {metrics.get('precision', 'N/A')}")
        _log.info(f"  Recall:      {metrics.get('recall', 'N/A')}")
    _log.info(f"  最佳模型:    {best_path}")
    _log.info(f"  实验目录:    {exp_dir}")
    _log.info("=" * 60)

    log("训练完成",
        mAP50=metrics.get("mAP50"),
        mAP50_95=metrics.get("mAP50-95"),
        best_model=str(best_path),
    )

    return best_path


@time_it
def validate(weights_path: str, data: str, imgsz: int = 640,
             device: str = "auto") -> Dict[str, Any]:
    """对训练好的模型执行验证 (val).

    Args:
        weights_path: best.pt 路径.
        data:         data.yaml 路径.
        imgsz:        图像尺寸.
        device:       设备.

    Returns:
        {mAP50, mAP50-95, precision, recall}.
    """
    _log.info(f"验证模型: {weights_path}")
    model = YOLO(weights_path)
    results = model.val(data=data, imgsz=imgsz, device=device)
    metrics = {
        "mAP50": f"{results.box.map50:.4f}",
        "mAP50-95": f"{results.box.map:.4f}",
        "precision": f"{results.box.mp:.4f}",
        "recall": f"{results.box.mr:.4f}",
    }
    _log.info(f"  验证结果: mAP50={metrics['mAP50']}, mAP50-95={metrics['mAP50-95']}")
    log("验证完成", **metrics)
    return metrics


# ── 内部 ──

def _find_pretrained() -> str:
    """查找预训练权重: training/ 目录 → models/pretrained/ → 自动下载."""
    candidates = [
        PRETRAINED_MODELS_DIR / "yolo11n.pt",
        PRETRAINED_MODELS_DIR / "yolo26n.pt",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    # 自动下载到 models/pretrained/
    url = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
    _log.info(f"本地无预训练权重, 自动下载 yolo11n.pt -> {PRETRAINED_MODELS_DIR}")
    import urllib.request
    PRETRAINED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dst = PRETRAINED_MODELS_DIR / "yolo11n.pt"
    if not dst.exists():
        urllib.request.urlretrieve(url, str(dst))
    return str(dst)


def _find_latest_exp() -> Optional[Path]:
    """找到最新的训练实验目录 (从项目根搜索)."""
    from od_platform.common.paths import ROOT_DIR
    for pattern in [
        "runs/train/*/weights/best.pt",
        "runs/detect/*/weights/best.pt",
        "runs/detect/*/*/weights/best.pt",
        "runs/detect/*/*/*/weights/best.pt",
    ]:
        runs = sorted(ROOT_DIR.glob(pattern), key=os.path.getmtime)
        if runs:
            return runs[-1].parent.parent
    return None


def _collect_metrics(exp_dir: Path) -> Dict[str, Any]:
    """从实验目录收集最终指标 (映射为短名称)."""
    metrics: Dict[str, Any] = {}
    csv_path = exp_dir / "results.csv"
    if not csv_path.exists():
        return metrics

    lines = csv_path.read_text().strip().split("\n")
    if len(lines) <= 1:
        return metrics

    # 取最佳 mAP50 那行的指标
    headers = [h.strip() for h in lines[0].split(",")]
    best_row = None
    best_map = -1.0
    map_idx = next((i for i, h in enumerate(headers) if "mAP50" in h and "95" not in h), None)
    for line in lines[1:]:
        vals = line.strip().split(",")
        if map_idx is not None and map_idx < len(vals):
            try:
                v = float(vals[map_idx])
                if v > best_map:
                    best_map = v
                    best_row = vals
            except ValueError:
                pass
    if best_row is None:
        best_row = lines[-1].strip().split(",")

    short_map = {
        "metrics/precision(B)": "precision",
        "metrics/recall(B)": "recall",
        "metrics/mAP50(B)": "mAP50",
        "metrics/mAP50-95(B)": "mAP50-95",
    }
    for h, v in zip(headers, best_row):
        name = short_map.get(h, h)
        try:
            metrics[name] = f"{float(v):.3f}"
        except ValueError:
            metrics[name] = str(v)
    return metrics
