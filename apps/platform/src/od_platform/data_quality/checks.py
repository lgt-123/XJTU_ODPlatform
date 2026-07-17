#!usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :checks.py
# @Project   :XJTU-ODPlatform
# @Function  :数据质量检测 — 标注校验 / 图片完整性 / 类别分布 / 划分验证.

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from od_platform.common import log
from od_platform.common.logging_utils import get_logger
from od_platform.common.paths import IMAGE_EXTS

_log = get_logger(logger_name="od_platform.quality")


def check_annotations(dataset_dir: Path) -> Dict[str, Any]:
    """标注合法性: bbox 越界 / 零面积 / 无效类别 / 空标注.

    Returns:
        {status, summary, total_labels, total_images, invalid_bboxes, empty_labels}
    """
    label_dirs = _find_label_dirs(dataset_dir)
    if not label_dirs:
        return {"status": "warn", "summary": "未找到 labels 目录", "details": []}

    invalid_bboxes: List[Dict] = []
    empty_labels: List[str] = []
    total_labels = 0
    total_images = 0

    for role, lbl_dir in label_dirs:
        img_dir = dataset_dir / "images" / role
        for txt_path in sorted(lbl_dir.glob("*.txt")):
            total_images += 1
            lines = txt_path.read_text(encoding="utf-8").strip().split("\n")
            if not lines or (len(lines) == 1 and not lines[0]):
                empty_labels.append(f"{role}/{txt_path.name}")
                continue

            for line in lines:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    invalid_bboxes.append({
                        "file": f"{role}/{txt_path.name}",
                        "reason": f"字段数={len(parts)}",
                        "line": line[:60],
                    })
                    continue
                try:
                    cls_id, cx, cy, w, h = [float(x) for x in parts]
                except ValueError:
                    invalid_bboxes.append({
                        "file": f"{role}/{txt_path.name}",
                        "reason": "非数值",
                        "line": line[:60],
                    })
                    continue
                total_labels += 1
                # 归一化坐标应在 [0,1]
                for val, name in [(cx, "cx"), (cy, "cy"), (w, "w"), (h, "h")]:
                    if val < 0 or val > 1.1:  # 1.1 容忍轻微越界
                        invalid_bboxes.append({
                            "file": f"{role}/{txt_path.name}",
                            "reason": f"{name}={val:.3f} 越界",
                            "line": line[:60],
                        })
                        break
                # 宽高不为 0
                if w <= 0 or h <= 0:
                    invalid_bboxes.append({
                        "file": f"{role}/{txt_path.name}",
                        "reason": f"零面积 bbox (w={w}, h={h})",
                        "line": line[:60],
                    })

    if invalid_bboxes:
        status = "fail"
        summary = f"{len(invalid_bboxes)} 个无效 bbox"
    elif empty_labels:
        status = "pass"
        summary = f"{len(empty_labels)} 个空标注 (背景图, YOLO 合法)"
    else:
        status = "pass"
        summary = "所有标注格式正确"

    return {
        "name": "标注合法性",
        "status": status,
        "summary": summary,
        "total_labels": total_labels,
        "total_images": total_images,
        "invalid_bboxes": invalid_bboxes,
        "empty_labels": empty_labels,
    }


def check_pairing(dataset_dir: Path) -> Dict[str, Any]:
    """图片-标注配对: 检测孤儿图片和孤儿标注.

    Returns:
        {status, summary, orphan_images, orphan_labels}
    """
    label_dirs = _find_label_dirs(dataset_dir)
    if not label_dirs:
        return {"status": "warn", "summary": "未找到 labels 目录"}

    orphan_images: List[str] = []
    orphan_labels: List[str] = []

    for role, lbl_dir in label_dirs:
        img_dir = dataset_dir / "images" / role
        if not img_dir.exists():
            orphan_labels.extend([f"{role}/{p.name}" for p in lbl_dir.glob("*.txt")])
            continue

        imgs = {p.stem for p in img_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS}
        lbls = {p.stem for p in lbl_dir.glob("*.txt")}

        orphan_images.extend([f"{role}/{n}" for n in sorted(imgs - lbls)])
        orphan_labels.extend([f"{role}/{n}.txt" for n in sorted(lbls - imgs)])

    if orphan_images or orphan_labels:
        return {
            "name": "图片-标注配对",
            "status": "fail",
            "summary": f"{len(orphan_images)} 张图片缺标注, {len(orphan_labels)} 个标注缺图片",
            "orphan_images": orphan_images[:50],
            "orphan_labels": orphan_labels[:50],
        }
    return {"name": "图片-标注配对", "status": "pass",
            "summary": "图片与标注完全配对"}


def check_class_distribution(dataset_dir: Path) -> Dict[str, Any]:
    """类别分布: 检测类别不平衡.

    Returns:
        {status, summary, distribution, imbalance_ratio}
    """
    label_dirs = _find_label_dirs(dataset_dir)
    if not label_dirs:
        return {"status": "warn", "summary": "未找到 labels 目录"}

    all_counts: Counter = Counter()
    per_split: Dict[str, Counter] = {}

    for role, lbl_dir in label_dirs:
        cnt: Counter = Counter()
        for txt_path in lbl_dir.glob("*.txt"):
            for line in txt_path.read_text(encoding="utf-8").strip().split("\n"):
                if line.strip():
                    cls_id = int(line.split()[0])
                    cnt[cls_id] += 1
        per_split[role] = cnt
        all_counts.update(cnt)

    if not all_counts:
        return {"name": "类别分布", "status": "warn", "summary": "无标注数据"}

    max_c = max(all_counts.values())
    min_c = min(all_counts.values())
    ratio = max_c / max(min_c, 1)

    if ratio > 10:
        status = "fail"
        summary = f"严重不平衡: 最多 {max_c} vs 最少 {min_c} (比率 {ratio:.1f}:1)"
    elif ratio > 5:
        status = "warn"
        summary = f"轻度不平衡: 最多 {max_c} vs 最少 {min_c} (比率 {ratio:.1f}:1)"
    else:
        status = "pass"
        summary = f"分布均衡 (比率 {ratio:.1f}:1)"

    return {
        "name": "类别分布",
        "status": status,
        "summary": summary,
        "total": dict(all_counts),
        "per_split": {k: dict(v) for k, v in per_split.items()},
        "imbalance_ratio": ratio,
    }


def check_split_integrity(dataset_dir: Path) -> Dict[str, Any]:
    """划分完整性: train/val/test 之间不应有重叠图片.

    Returns:
        {status, summary, overlaps}
    """
    label_dirs = _find_label_dirs(dataset_dir)
    if len(label_dirs) < 2:
        return {"name": "划分完整性", "status": "pass", "summary": "单划分, 无重叠"}

    stems: Dict[str, set] = {}
    for role, lbl_dir in label_dirs:
        stems[role] = {p.stem for p in lbl_dir.glob("*.txt")}

    overlaps: List[str] = []
    roles = list(stems.keys())
    for i in range(len(roles)):
        for j in range(i + 1, len(roles)):
            common = stems[roles[i]] & stems[roles[j]]
            for name in sorted(common)[:20]:
                overlaps.append(f"{roles[i]} ∩ {roles[j]}: {name}")

    if overlaps:
        return {
            "name": "划分完整性",
            "status": "fail",
            "summary": f"{len(overlaps)} 张图片跨划分重复",
            "overlaps": overlaps,
        }
    return {"name": "划分完整性", "status": "pass", "summary": "train/val/test 无重叠"}


def check_image_integrity(dataset_dir: Path, sample: int = 50) -> Dict[str, Any]:
    """图片完整性: 抽样检查图片文件是否可读.

    Returns:
        {status, summary, corrupt, total_checked}
    """
    img_dirs = [(d.name, d) for d in (dataset_dir / "images").iterdir()
                if d.is_dir()] if (dataset_dir / "images").exists() else []

    corrupt: List[str] = []
    checked = 0

    for role, img_dir in img_dirs:
        for img_path in sorted(img_dir.glob("*")):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            checked += 1
            if sample > 0 and checked > sample:
                break
            try:
                with open(img_path, "rb") as f:
                    header = f.read(4)
                if not header:
                    corrupt.append(f"{role}/{img_path.name} (空文件)")
                    continue
                # JPEG: FF D8, PNG: 89 50 4E 47
                if header[:2] == b"\xff\xd8":
                    pass  # JPEG
                elif header[:4] == b"\x89PNG":
                    pass  # PNG
                elif header[:4] == b"RIFF":
                    pass  # WebP
                else:
                    corrupt.append(f"{role}/{img_path.name} (未知格式: {header.hex()})")
            except OSError as e:
                corrupt.append(f"{role}/{img_path.name} (无法读取: {e})")
        if sample > 0 and checked >= sample:
            break

    if corrupt:
        return {
            "name": "图片完整性 (抽样)", "status": "fail",
            "summary": f"{len(corrupt)}/{checked} 张图片异常",
            "corrupt": corrupt, "total_checked": checked,
        }
    return {
        "name": "图片完整性 (抽样)", "status": "pass",
        "summary": f"{checked} 张图片均正常", "total_checked": checked,
    }


def check_bbox_statistics(dataset_dir: Path) -> Dict[str, Any]:
    """bbox 统计: 尺寸 / 宽高比 / 位置分布.

    Returns:
        {status, summary, sizes, aspect_ratios, tiny_bboxes}
    """
    label_dirs = _find_label_dirs(dataset_dir)
    if not label_dirs:
        return {"status": "warn", "summary": "未找到 labels 目录"}

    widths: List[float] = []
    heights: List[float] = []
    ratios: List[float] = []
    tiny_count = 0
    total = 0

    for _, lbl_dir in label_dirs:
        for txt_path in lbl_dir.glob("*.txt"):
            for line in txt_path.read_text(encoding="utf-8").strip().split("\n"):
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 5:
                    continue
                w_val = float(parts[3])
                h_val = float(parts[4])
                if w_val <= 0 or h_val <= 0:
                    continue
                total += 1
                widths.append(w_val)
                heights.append(h_val)
                ratios.append(w_val / max(h_val, 0.001))
                if w_val < 0.01 or h_val < 0.01:
                    tiny_count += 1

    if total == 0:
        return {"name": "bbox 统计", "status": "warn", "summary": "无有效 bbox"}

    tiny_pct = tiny_count / total * 100
    if tiny_pct > 10:
        status = "warn"
        summary = f"极小 bbox 占比 {tiny_pct:.1f}%"
    else:
        status = "pass"
        summary = f"bbox 尺寸正常 (极小 {tiny_pct:.1f}%)"

    return {
        "name": "bbox 统计",
        "status": status,
        "summary": summary,
        "total_bboxes": total,
        "avg_width": sum(widths) / len(widths) if widths else 0,
        "avg_height": sum(heights) / len(heights) if heights else 0,
        "avg_ratio": sum(ratios) / len(ratios) if ratios else 0,
        "tiny_bbox_pct": tiny_pct,
    }


def check_dataset_info(dataset_dir: Path) -> Dict[str, Any]:
    """数据集概览: 每划分的图片数 / 标注数 / bbox 数.

    Returns:
        {status, summary, per_split: {role: {images, labels, bboxes}}}
    """
    label_dirs = _find_label_dirs(dataset_dir)
    per_split: Dict[str, Dict[str, int]] = {}
    total_images = 0
    total_labels = 0
    total_bboxes = 0

    for role, lbl_dir in label_dirs:
        img_dir = dataset_dir / "images" / role
        imgs = 0
        if img_dir.exists():
            imgs = sum(1 for p in img_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS)
        lbls = 0
        bboxes = 0
        for txt_path in lbl_dir.glob("*.txt"):
            lbls += 1
            for line in txt_path.read_text(encoding="utf-8").strip().split("\n"):
                if line.strip():
                    bboxes += 1
        per_split[role] = {"images": imgs, "labels": lbls, "bboxes": bboxes}
        total_images += imgs
        total_labels += lbls
        total_bboxes += bboxes

    return {
        "name": "数据集概览",
        "status": "pass",
        "summary": f"{total_images} 图片, {total_bboxes} 个 bbox ({len(per_split)} 个划分)",
        "per_split": per_split,
    }


# ── 工具 ──



def _find_label_dirs(dataset_dir: Path) -> List[Tuple[str, Path]]:
    """找到 dataset_dir 下的 labels/{train,val,test} 目录."""
    lbl_root = dataset_dir / "labels"
    if not lbl_root.exists():
        return []
    return [(d.name, d) for d in sorted(lbl_root.iterdir()) if d.is_dir()]
