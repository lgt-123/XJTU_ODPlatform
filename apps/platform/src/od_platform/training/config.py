#!usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :config.py
# @Project   :XJTU-ODPlatform
# @Function  :配置治理 — Pydantic 模型 (Reader + Validator + Merger + Generator).

"""四位一体配置系统.

  1. Validator: Pydantic 自动校验类型和范围 (Field ge/le/gt)
  2. Reader:    from_yaml() / from_cli() 读取不同来源
  3. Merger:    CLI > yaml > 默认值, merge() 逐层覆盖
  4. Generator: to_yaml() 生成带注释的配置文件 (配置即文档)

  设计原则:
    - 公共参数从 _BaseConfig 继承 (train / eval / infer 共享)
    - 专用参数放在子类, 互不污染
    - merge() 优先级: kwargs > CLI > yaml > 默认值
"""

from __future__ import annotations

import yaml
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from pydantic import BaseModel, Field, model_validator
from od_platform.common.paths import PROCESS_DATA_DIR


# ============================================================
# 公共参数 — train / eval / infer 都从这里继承
# ============================================================

class _BaseConfig(BaseModel):
    """训练、评估、推理共享的公共参数."""

    # ── 数据 ──
    data: str = Field(default="", description="数据集名或 data.yaml 路径")
    imgsz: int = Field(default=640, ge=32, le=2048,
                       description="输入图像尺寸 (px)")

    # ── 模型 ──
    model: Optional[str] = Field(
        default=None,
        description="预训练权重路径 (None=自动查找 yolo11n.pt)",
    )

    # ── 设备 ──
    device: str = Field(default="auto",
                        description="训练设备: cpu / 0 / 0,1 / auto")

    # ── 批次 ──
    batch: int = Field(default=16, ge=1, le=512,
                       description="批次大小 (GPU 显存不够时减小)")


class TrainingConfig(_BaseConfig):
    """YOLO 训练专用配置 — 所有参数带校验和说明."""

    # ── 训练超参 ──
    epochs: int = Field(default=100, ge=1, le=10000,
                        description="训练轮数 (建议 100-300)")
    workers: int = Field(default=8, ge=0, le=64,
                         description="数据加载线程数")
    lr0: float = Field(default=0.01, gt=0, le=1.0,
                       description="初始学习率 (SGD)")
    lrf: float = Field(default=0.01, gt=0, le=1.0,
                       description="最终学习率因子 (lr0 * lrf = 最终学习率)")
    momentum: float = Field(default=0.937, ge=0, le=1.0,
                            description="SGD momentum")
    weight_decay: float = Field(default=0.0005, ge=0, le=0.1,
                                description="权重衰减 (L2 正则化)")
    warmup_epochs: int = Field(default=3, ge=0, le=50,
                               description="学习率 warmup 轮数")
    patience: int = Field(default=50, ge=0,
                          description="早停耐心 (0=禁用)")

    # ── 数据增强 ──
    mosaic: float = Field(default=1.0, ge=0, le=1.0,
                          description="Mosaic 增强概率 (4 图拼接)")
    mixup: float = Field(default=0.0, ge=0, le=1.0,
                         description="MixUp 增强概率 (2 图混合)")
    hsv_h: float = Field(default=0.015, ge=0, le=0.5,
                         description="HSV-Hue 色调增强幅度")
    hsv_s: float = Field(default=0.7, ge=0, le=1.0,
                         description="HSV-Saturation 饱和度增强幅度")
    hsv_v: float = Field(default=0.4, ge=0, le=1.0,
                         description="HSV-Value 明度增强幅度")
    degrees: float = Field(default=0.0, ge=0, le=180.0,
                           description="随机旋转角度 (±degrees)")
    translate: float = Field(default=0.1, ge=0, le=0.5,
                             description="随机平移比例")
    scale: float = Field(default=0.5, ge=0, le=1.0,
                         description="随机缩放比例")
    fliplr: float = Field(default=0.5, ge=0, le=1.0,
                          description="水平翻转概率")

    # ── 输出 ──
    project: str = Field(default="runs/train",
                         description="实验根目录 (相对路径从项目根解析)")
    name: str = Field(default="exp",
                      description="实验名称 (自动加时间戳)")
    exist_ok: bool = Field(default=True,
                           description="允许覆盖已有实验目录")
    save_period: int = Field(default=10, ge=-1,
                             description="每 N 轮保存一次 (-1=仅 best)")
    resume: bool = Field(default=False,
                         description="从上次中断恢复训练")

    @model_validator(mode="after")
    def resolve_data(self) -> "TrainingConfig":
        """自动解析 data 路径 + 生成实验名."""
        data_path = Path(self.data)
        if not data_path.exists() and self.data:
            candidate = PROCESS_DATA_DIR / self.data / "data.yaml"
            if candidate.exists():
                object.__setattr__(self, "data", str(candidate))
        # 自动生成实验名: {数据集}_{日期}
        if self.name == "exp" and self.data:
            ds = Path(self.data).parent.name if "/" in self.data or "\\" in self.data else self.data
            ts = datetime.now().strftime("%m%d_%H%M")
            object.__setattr__(self, "name", f"{ds}_{ts}")
        return self


# ============================================================
# Reader — 从 YAML 文件读取
# ============================================================

def from_yaml(path: str | Path) -> Dict[str, Any]:
    """读取 YAML 配置文件, 返回纯 dict.

    相对路径自动从项目根解析 (通过 ROOT_DIR).
    """
    path = Path(path)
    if not path.is_absolute():
        from od_platform.common.paths import ROOT_DIR
        path = ROOT_DIR / path
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise yaml.YAMLError(f"配置文件内容不是字典: {path}")
    # YAML 中 "None" 是字符串, 需转为 Python None
    for k, v in data.items():
        if v == "None" or v == "none":
            data[k] = None
        elif v == "True":
            data[k] = True
        elif v == "False":
            data[k] = False
    return data


# ============================================================
# Merger — CLI > yaml > 默认值
# ============================================================

def merge(
    yaml_kwargs: Optional[Dict[str, Any]] = None,
    cli_kwargs: Optional[Dict[str, Any]] = None,
) -> TrainingConfig:
    """按优先级合并: CLI > yaml > 默认值.

    1. YAML 做基础 (没写的字段用 Pydantic 默认值)
    2. CLI 非 None 字段覆盖 YAML

    Args:
        yaml_kwargs: YAML 文件读出的参数.
        cli_kwargs:  CLI 传入的参数.

    Returns:
        合并后的 TrainingConfig (已通过 Pydantic 校验)."""
    return _build_merged(yaml_kwargs, cli_kwargs)


def _build_merged(
    yaml_kwargs: Optional[Dict[str, Any]] = None,
    cli_kwargs: Optional[Dict[str, Any]] = None,
) -> TrainingConfig:
    """实际合并逻辑."""
    base = dict(yaml_kwargs) if yaml_kwargs else {}
    cfg = TrainingConfig(**base)
    if cli_kwargs:
        for k, v in cli_kwargs.items():
            if v is not None and v != "" and hasattr(cfg, k):
                setattr(cfg, k, v)
    return cfg


# ============================================================
# Generator — 配置即文档
# ============================================================

def to_yaml(config: TrainingConfig, output: Optional[str | Path] = None) -> str:
    """将 TrainingConfig 导出为带注释的 YAML 文件 (配置即文档).

    Args:
        config: TrainingConfig 实例.
        output: 输出路径 (None = 只返回字符串, 不写文件).

    Returns:
        YAML 字符串.
    """
    lines: list[str] = []
    lines.append(f"# ODPlatform 训练配置")
    lines.append(f"# 生成时间: {datetime.now().isoformat()}")
    lines.append(f"# 数据集:    {config.data}")
    lines.append(f"#")
    lines.append(f"# 合并优先级: CLI 参数 > YAML 文件 > 默认值")
    lines.append(f"# 用法:       odp train --yaml this_file.yaml")
    lines.append(f"")

    fields = TrainingConfig.model_fields
    model = config.model_dump()

    sections = [
        ("数据", ["data", "imgsz", "batch", "workers"]),
        ("模型", ["model", "resume"]),
        ("训练超参", ["epochs", "lr0", "lrf", "momentum", "weight_decay",
                     "warmup_epochs", "patience"]),
        ("数据增强", ["mosaic", "mixup", "hsv_h", "hsv_s", "hsv_v",
                     "degrees", "translate", "scale", "fliplr"]),
        ("输出", ["project", "name", "exist_ok", "save_period"]),
        ("设备", ["device"]),
    ]

    for section_name, keys in sections:
        lines.append(f"# {'─' * 50}")
        lines.append(f"# {section_name}")
        lines.append(f"# {'─' * 50}")
        for k in keys:
            if k not in fields:
                continue
            desc = (fields[k].description or "").replace("\n", " ")
            default_val = fields[k].default
            current_val = model.get(k)

            lines.append(f"# {desc}")
            if current_val != default_val:
                lines.append(f"# (默认: {default_val})")
            # Windows 路径反斜杠会被 YAML 当作转义符, 统一用正斜杠
            # None 值输出为 YAML null (~), 避免被当成字符串 "None"
            if current_val is None:
                val_str = "~"
            elif isinstance(current_val, bool):
                val_str = str(current_val).lower()
            elif isinstance(current_val, str) and "\\" in current_val:
                val_str = current_val.replace("\\", "/")
            else:
                val_str = str(current_val)
            lines.append(f"{k}: {val_str}")
            lines.append(f"")

    yaml_str = "\n".join(lines)
    if output:
        Path(output).write_text(yaml_str, encoding="utf-8")
    return yaml_str


# ============================================================
# 训练配置 → ultralytics kwargs
# ============================================================

def config_to_train_kwargs(cfg: TrainingConfig) -> Dict[str, Any]:
    """将 TrainingConfig 转为 ultralytics model.train() 可接受的参数."""
    kwargs = cfg.model_dump(exclude={"model", "resume"})
    if kwargs.get("device") == "auto":
        kwargs["device"] = None
    # 相对路径 → 绝对路径 (避免 ultralytics 自动加 detect/ 前缀)
    if "project" in kwargs and kwargs["project"]:
        p = Path(kwargs["project"])
        if not p.is_absolute():
            from od_platform.common.paths import ROOT_DIR
            kwargs["project"] = str(ROOT_DIR / p)
    return kwargs
