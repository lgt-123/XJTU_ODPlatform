#!/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :convert_dataset.py
# @Author    :ODPlatform Team
# @Project   :XJTU-ODPlatform
# @Function  :自适应数据集转换 — COCO JSON → YOLO 格式, 自动检测预分割或按比例划分.

"""自适应数据集转换脚本.

功能:
  1. 自动检测 data/raw/ 下的 COCO JSON 标注
  2. 根据 JSON 文件名或数量推断 train/val/test 身份
  3. 将 COCO bbox 转为 YOLO 归一化格式 (class_id cx cy w h)
  4. 按 7:2:1 划分 (或保持已有的预分割)
  5. 生成 data.yaml 配置文件

用法:
  python scripts/convert_dataset.py                     # 自动检测
  python scripts/convert_dataset.py --split 7:2:1      # 指定划分比例
  python scripts/convert_dataset.py --dry-run          # 只预览, 不写文件
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# 找到项目根
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "apps" / "platform" / "src"))

try:
    from od_platform.common.paths import RAW_DATA_DIR, PROCESS_DATA_DIR
    from od_platform.common.logging_utils import log
    from od_platform.common.string_utils import print_table
except ImportError:
    # 回退: 不依赖 od_platform 包
    RAW_DATA_DIR = _PROJECT_ROOT / "data" / "raw"
    PROCESS_DATA_DIR = _PROJECT_ROOT / "data" / "processed"

    def log(step: str, **kw: Any) -> dict:
        print(f"[LOG] {step} {kw}")
        return {}

    def print_table(rows, title="", col_width=28, align="<"):
        if title:
            print(f"\n  {title}")
        for k, v in rows:
            print(f"    {k:<{col_width}}  {v}")

RANDOM_SEED = 42
_SUPPORTED_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


# ============================================================
# 1. 数据集发现
# ============================================================

def _discover_coco_datasets(raw_dir: Path) -> List[Dict[str, Any]]:
    """递归扫描 raw_dir, 找到所有含 COCO JSON 的数据集目录.

    Returns:
        [{"root": Path, "images_dir": Path, "annotations": [Path, ...]}, ...]
    """
    datasets: List[Dict[str, Any]] = []
    seen: set[str] = set()

    for json_path in sorted(raw_dir.rglob("*.json")):
        # 跳过非 COCO 的 JSON
        if json_path.parent.resolve() in seen:
            continue
        try:
            with open(json_path, encoding="utf-8") as fh:
                data = json.load(fh)
        except (json.JSONDecodeError, OSError):
            continue
        if not all(k in data for k in ("images", "annotations", "categories")):
            continue

        # 确定 images 目录
        anno_dir = json_path.parent
        candidates = [
            anno_dir / "images",
            anno_dir.parent / "images",
            anno_dir.parent.parent / "images",
            raw_dir / "images",
        ]
        images_dir = None
        for c in candidates:
            if c.exists() and any(c.iterdir()):
                images_dir = c
                break
        if images_dir is None:
            log("跳过: 找不到 images 目录", json=str(json_path))
            continue

        # 收集该目录下所有 COCO JSON
        all_annos = sorted([
            p for p in anno_dir.glob("*.json")
            if _is_coco_json(p)
        ])

        dataset_root = images_dir.parent
        key = str(dataset_root.resolve())
        if key not in seen:
            seen.add(key)
            datasets.append({
                "name": dataset_root.name,
                "root": dataset_root,
                "images_dir": images_dir,
                "annotations": all_annos,
            })

    return datasets


def _is_coco_json(path: Path) -> bool:
    """快速检查是否为 COCO JSON 文件."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return all(k in data for k in ("images", "annotations", "categories"))
    except (json.JSONDecodeError, OSError):
        return False


# ============================================================
# 2. COCO → YOLO 转换
# ============================================================

def _coco_to_yolo(
    coco_path: Path,
    images_dir: Path,
    output_img_dir: Path,
    output_label_dir: Path,
    categories: List[Dict],
    copy_images: bool = True,
) -> int:
    """将单个 COCO JSON 转为 YOLO 格式 txt 文件.

    Returns:
        成功转换的图片数量.
    """
    with open(coco_path, encoding="utf-8") as fh:
        coco = json.load(fh)

    # 建立 image_id → file_name / width / height 的索引
    img_map: Dict[int, Dict] = {}
    for img in coco["images"]:
        img_map[img["id"]] = img

    # 建立 image_id → annotations 的索引
    ann_map: Dict[int, List[Dict]] = {}
    for ann in coco.get("annotations", []):
        img_id = ann["image_id"]
        ann_map.setdefault(img_id, []).append(ann)

    converted = 0
    for img_id, img_info in img_map.items():
        file_name = img_info["file_name"]
        img_path = images_dir / file_name
        if not img_path.exists():
            continue

        w = img_info["width"]
        h = img_info["height"]

        # 写 YOLO 标注
        anns = ann_map.get(img_id, [])
        lines: List[str] = []
        for ann in anns:
            cat_id = ann["category_id"]
            bbox = ann["bbox"]  # COCO: [x, y, width, height] (像素坐标)

            # 转为 YOLO: [class_id, cx, cy, w, h] (归一化)
            x, y, bw, bh = bbox
            cx = (x + bw / 2) / w
            cy = (y + bh / 2) / h
            nw = bw / w
            nh = bh / h
            lines.append(f"{cat_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        output_label_dir.mkdir(parents=True, exist_ok=True)
        label_name = Path(file_name).stem + ".txt"
        (output_label_dir / label_name).write_text("\n".join(lines), encoding="utf-8")

        if copy_images:
            output_img_dir.mkdir(parents=True, exist_ok=True)
            dst = output_img_dir / file_name
            if not dst.exists():
                shutil.copy2(img_path, dst)

        converted += 1

    return converted


# ============================================================
# 3. 自动推断分割身份
# ============================================================

def _infer_split_role(
    anno_files: List[Path],
) -> List[Tuple[Path, str]]:
    """根据文件名或数量推断 train/val/test 身份.

    规则 (按优先级):
      1. 文件名含 'train'/'val'/'test' → 直接映射
      2. 有 3 个文件: 按数量排序, 最大的=train, 中间的=val, 最小的=test
      3. 有 2 个文件: 最大的=train, 小的=val
      4. 只有 1 个: 一律=train (后续会按比例自动划分)
    """
    roles: List[Tuple[Path, str]] = []

    for p in anno_files:
        name_lower = p.stem.lower()
        if "train" in name_lower:
            roles.append((p, "train"))
        elif "val" in name_lower or "valid" in name_lower:
            roles.append((p, "val"))
        elif "test" in name_lower:
            roles.append((p, "test"))
        else:
            roles.append((p, "unknown"))

    # 处理 unknown 的文件: 按数量推断
    unknowns = [(p, r) for p, r in roles if r == "unknown"]
    knowns = [(p, r) for p, r in roles if r != "unknown"]

    if unknowns:
        # 按 JSON 内 image 数量排序
        unknown_with_sizes = []
        for p, _ in unknowns:
            try:
                with open(p, encoding="utf-8") as fh:
                    data = json.load(fh)
                unknown_with_sizes.append((p, len(data.get("images", []))))
            except (json.JSONDecodeError, OSError):
                unknown_with_sizes.append((p, 0))

        unknown_with_sizes.sort(key=lambda x: x[1], reverse=True)
        existing_roles = {r for _, r in knowns}
        role_queue = ["train", "val", "test"]
        for r in existing_roles:
            if r in role_queue:
                role_queue.remove(r)

        for (p, _), role in zip(unknown_with_sizes, role_queue):
            knowns.append((p, role))

    return knowns


# ============================================================
# 4. 主流程
# ============================================================

def convert_dataset(
    raw_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    split_ratio: Tuple[float, float, float] = (0.7, 0.2, 0.1),
    copy_images: bool = True,
    dry_run: bool = False,
) -> None:
    """主入口: 发现数据集 → 转换格式 → 划分 train/val/test → 生成 data.yaml.

    Args:
        raw_dir:    原始数据目录, 默认 data/raw.
        output_dir: 输出目录, 默认 data/processed.
        split_ratio: (train, val, test) 比例.
        copy_images: 是否复制图片到输出目录.
        dry_run:     只打印计划, 不写文件.
    """
    if raw_dir is None:
        raw_dir = RAW_DATA_DIR
    if output_dir is None:
        output_dir = PROCESS_DATA_DIR

    log("数据集转换开始", raw=str(raw_dir), output=str(output_dir))

    datasets = _discover_coco_datasets(raw_dir)

    if not datasets:
        log("未发现 COCO 格式数据集, 跳过")
        print("\n[INFO] 未在 data/raw/ 下发现 COCO JSON 标注文件。")
        print("  请按以下结构组织数据:")
        print("    data/raw/<数据集名>/images/    ← 图片")
        print("    data/raw/<数据集名>/annotations/ ← COCO JSON")
        return

    random.seed(RANDOM_SEED)

    for ds in datasets:
        name = ds["name"]
        images_dir: Path = ds["images_dir"]
        anno_files: List[Path] = ds["annotations"]

        print(f"\n{'=' * 60}")
        print(f"  数据集: {name}")
        print(f"  图片目录: {images_dir}")
        print(f"  标注文件: {len(anno_files)} 个")
        print(f"{'=' * 60}")

        # 推断分割身份
        split_roles = _infer_split_role(anno_files)
        has_presplit = all(r != "unknown" for _, r in split_roles)

        # 收集所有图片
        all_images = sorted([
            p for p in images_dir.rglob("*")
            if p.suffix.lower() in _SUPPORTED_IMAGE_EXTS
        ])

        # 读取 categories
        categories: List[Dict] = []
        if anno_files:
            with open(anno_files[0], encoding="utf-8") as fh:
                categories = json.load(fh).get("categories", [])

        print(f"\n  类别 ({len(categories)} 个):")
        for cat in categories:
            print(f"    {cat['id']}: {cat['name']}")

        ds_output = output_dir / name
        stats: List[Tuple[str, str]] = []

        if has_presplit:
            # ── 已有预分割: 直接按文件转换 ──
            print(f"\n  [自动检测] 标注文件已预分割:")
            for anno_path, role in split_roles:
                with open(anno_path, encoding="utf-8") as fh:
                    count = len(json.load(fh).get("images", []))
                print(f"    {role:>6}: {anno_path.name} ({count} images)")

            for anno_path, role in split_roles:
                img_out = ds_output / "images" / role
                lbl_out = ds_output / "labels" / role
                if dry_run:
                    with open(anno_path, encoding="utf-8") as fh:
                        n = len(json.load(fh).get("images", []))
                    stats.append((f"  [{role}]", f"{n} images (dry-run)"))
                else:
                    n = _coco_to_yolo(
                        anno_path, images_dir, img_out, lbl_out,
                        categories, copy_images=copy_images,
                    )
                    stats.append((f"  [{role}]", f"{n} images converted"))

        else:
            # ── 无预分割: 按比例随机划分 ──
            single_anno = anno_files[0]
            print(f"\n  [自动划分] 只有 1 个标注文件, 按 {split_ratio} 划分")

            with open(single_anno, encoding="utf-8") as fh:
                coco = json.load(fh)

            all_img_list = coco["images"][:]
            random.shuffle(all_img_list)
            n = len(all_img_list)
            n_train = int(n * split_ratio[0])
            n_val = int(n * split_ratio[1])

            splits = {
                "train": all_img_list[:n_train],
                "val": all_img_list[n_train:n_train + n_val],
                "test": all_img_list[n_train + n_val:],
            }

            # 重建 per-split 的 image_id set
            ann_by_img: Dict[int, List] = {}
            for ann in coco.get("annotations", []):
                ann_by_img.setdefault(ann["image_id"], []).append(ann)

            for role in ("train", "val", "test"):
                img_out = ds_output / "images" / role
                lbl_out = ds_output / "labels" / role
                imgs_subset = splits[role]
                img_ids = {img["id"] for img in imgs_subset}

                if dry_run:
                    stats.append((f"  [{role}]", f"{len(imgs_subset)} images (dry-run)"))
                    continue

                img_out.mkdir(parents=True, exist_ok=True)
                lbl_out.mkdir(parents=True, exist_ok=True)
                count = 0
                for img_info in imgs_subset:
                    fname = img_info["file_name"]
                    src = images_dir / fname
                    if not src.exists():
                        continue
                    w, h = img_info["width"], img_info["height"]
                    lines = []
                    for ann in ann_by_img.get(img_info["id"], []):
                        cat_id = ann["category_id"]
                        x, y, bw, bh = ann["bbox"]
                        cx = (x + bw / 2) / w
                        cy = (y + bh / 2) / h
                        nw = bw / w
                        nh = bh / h
                        lines.append(f"{cat_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

                    lbl_name = Path(fname).stem + ".txt"
                    (lbl_out / lbl_name).write_text("\n".join(lines), encoding="utf-8")
                    if copy_images and not (img_out / fname).exists():
                        shutil.copy2(src, img_out / fname)
                    count += 1
                stats.append((f"  [{role}]", f"{count} images converted"))

        # 生成 data.yaml
        if not dry_run:
            yaml_content = _build_data_yaml(name, categories)
            ds_output.mkdir(parents=True, exist_ok=True)
            (ds_output / "data.yaml").write_text(yaml_content, encoding="utf-8")
            log("data.yaml 已生成", dataset=name)

        print_table(stats, title="转换结果")
        print(f"  输出目录: {ds_output}")

    log("数据集转换完成", datasets=len(datasets))
    print(f"\n{'=' * 60}")
    print("  全部转换完成!")
    print(f"{'=' * 60}")


def _build_data_yaml(name: str, categories: List[Dict]) -> str:
    """生成 YOLO data.yaml 内容."""
    names = {cat["id"]: cat["name"] for cat in categories}
    return (
        f"# {name} — auto-generated by convert_dataset.py\n"
        f"path: ../{name}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n\n"
        f"nc: {len(categories)}\n"
        f"names: {names}\n"
    )


# ============================================================
# CLI
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="自适应数据集转换 — COCO JSON → YOLO 格式 + train/val/test 划分",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  python scripts/convert_dataset.py               # 自动检测 + 默认 7:2:1\n"
            "  python scripts/convert_dataset.py --split 8:1:1 # 自定义比例\n"
            "  python scripts/convert_dataset.py --dry-run     # 只预览, 不写文件\n"
            "  python scripts/convert_dataset.py --no-copy     # 不复制图片 (只写标注)"
        ),
    )
    parser.add_argument("--split", type=str, default="7:2:1",
                        help="train:val:test 比例 (默认 7:2:1)")
    parser.add_argument("--dry-run", action="store_true",
                        help="只预览计划, 不写任何文件")
    parser.add_argument("--no-copy", action="store_true",
                        help="不复制图片, 只生成 YOLO 标注 txt")
    args = parser.parse_args()

    parts = args.split.split(":")
    if len(parts) != 3:
        print(f"无效比例: {args.split}, 应为 a:b:c 格式 (如 7:2:1)")
        sys.exit(1)
    try:
        ratio = tuple(float(p) / sum(float(x) for x in parts) for p in parts)
    except (ValueError, ZeroDivisionError):
        print(f"无效比例: {args.split}")
        sys.exit(1)

    convert_dataset(
        raw_dir=RAW_DATA_DIR,
        output_dir=PROCESS_DATA_DIR,
        split_ratio=ratio,
        copy_images=not args.no_copy,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
