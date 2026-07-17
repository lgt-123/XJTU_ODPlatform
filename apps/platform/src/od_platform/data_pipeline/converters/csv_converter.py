#!usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :csv_converter.py
# @Project   :XJTU-ODPlatform
# @Function  :CSV 标注 → YOLO 归一化 txt 格式转换器. drop 即注册.

from __future__ import annotations

import csv
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from od_platform.common import log
from od_platform.data_pipeline.registry import BaseConverter, register_converter

from od_platform.common.paths import IMAGE_EXTS, RANDOM_SEED


@register_converter("csv")
class CSVConverter(BaseConverter):
    """CSV 标注 → YOLO 归一化 txt 格式.

    支持的 CSV 格式:
      image,bounds
      vid_5_100.jpg,"xmin ymin xmax ymax [xmin2 ymin2 xmax2 ymax2 ...]"
    """

    @property
    def name(self) -> str:
        return "csv"

    # ── detect ──

    def detect(self, raw_dir: Path) -> Optional[List[Dict[str, Any]]]:
        """扫描 raw_dir, 找到含 CSV 标注的数据集目录."""
        datasets: List[Dict[str, Any]] = []
        seen: set[str] = set()

        for csv_path in sorted(raw_dir.rglob("*.csv")):
            key = str(csv_path.resolve())
            if key in seen:
                continue

            parent = csv_path.parent
            images_dir = self._find_images_dir(parent)
            if images_dir is None:
                # 如果没找到 dedicated images 目录, 用 CSV 所在目录本身
                images_dir = parent

            # 搜索所有子目录中的图片
            img_map: Dict[str, Path] = {}
            search_root = images_dir if images_dir != parent else parent
            for ext in IMAGE_EXTS:
                for p in search_root.rglob(f"*{ext}"):
                    img_map[p.name] = p
                    img_map[p.stem] = p

            img_names = self._parse_csv_images(csv_path)
            paired = sum(1 for n in img_names if n in img_map or Path(n).stem in img_map)
            if paired == 0:
                continue

            seen.add(key)
            datasets.append({
                "name": f"{csv_path.parent.name}_{csv_path.stem}",
                "root": parent,
                "images_dir": search_root,
                "csv_path": csv_path,
                "paired_count": paired,
            })

        return datasets or None

    # ── summarize ──

    def summarize(self, ds_info: Dict[str, Any]) -> Dict[str, Any]:
        """CSV 格式摘要."""
        csv_path: Path = ds_info["csv_path"]
        img_names = self._parse_csv_images(csv_path)
        return {
            "annot_count": len(img_names),
            "categories": [{"id": 0, "name": "object"}],
            "presplit": False,
            "presplit_detail": None,
        }

    # ── convert ──

    def _convert(
        self, ds_info: Dict[str, Any], output_dir: Path,
        split_ratio: Tuple[float, float, float],
        copy_images: bool, dry_run: bool,
    ) -> List[Tuple[str, str]]:
        """CSV → YOLO + 自动划分."""
        name: str = ds_info["name"]
        images_dir: Path = ds_info["images_dir"]
        csv_path: Path = ds_info["csv_path"]
        ds_output = output_dir / name

        # 解析 CSV: {image_name: [bbox_str, ...]}
        annotations = self._parse_csv(csv_path)
        if not annotations:
            log("CSV 解析无有效标注, 跳过", dataset=name)
            return []

        # 匹配图片
        pairs = self._match_images(annotations, images_dir)
        if not pairs:
            log("无有效图片配对, 跳过", dataset=name)
            return []

        # 归一化像素 bbox: 读取图片尺寸, 将 xmin/ymin/xmax/ymax 转为 0~1
        normalized_pairs: List[Tuple[Path, List[str]]] = []
        for img_path, bboxes in pairs:
            w, h = self._get_image_size(img_path)
            if w <= 1.0 and h <= 1.0:
                # 已归一化 (sample_submission 格式), 不改动
                w = h = 1.0
            norm_bboxes: List[str] = []
            for b in bboxes:
                parts = b.split()
                if len(parts) != 5:
                    continue
                cls_id, xmin, ymin, xmax, ymax = parts
                xmin_f, ymin_f = float(xmin), float(ymin)
                xmax_f, ymax_f = float(xmax), float(ymax)
                # 判断是否已归一化 (全部 <= 1.0)
                if max(xmin_f, ymin_f, xmax_f, ymax_f) <= 1.0:
                    # 已归一化, 直接转 YOLO (cx cy w h)
                    cx = (xmin_f + xmax_f) / 2
                    cy = (ymin_f + ymax_f) / 2
                    bw = xmax_f - xmin_f
                    bh = ymax_f - ymin_f
                else:
                    # 像素坐标, 归一化
                    cx = ((xmin_f + xmax_f) / 2) / w
                    cy = ((ymin_f + ymax_f) / 2) / h
                    bw = (xmax_f - xmin_f) / w
                    bh = (ymax_f - ymin_f) / h
                norm_bboxes.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            if norm_bboxes:
                normalized_pairs.append((img_path, norm_bboxes))

        pairs = normalized_pairs
        random.seed(RANDOM_SEED)
        random.shuffle(pairs)
        n = len(pairs)
        n_train = int(n * split_ratio[0])
        n_val = int(n * split_ratio[1])
        splits = {
            "train": pairs[:n_train],
            "val": pairs[n_train:n_train + n_val],
            "test": pairs[n_train + n_val:],
        }

        stats: List[Tuple[str, str]] = []
        for role in ("train", "val", "test"):
            subset = splits[role]
            img_out = ds_output / "images" / role
            lbl_out = ds_output / "labels" / role

            if dry_run:
                stats.append((f"  [{role}]", f"{len(subset)} images (dry-run)"))
                continue

            img_out.mkdir(parents=True, exist_ok=True)
            lbl_out.mkdir(parents=True, exist_ok=True)
            count = 0
            for img_path, bboxes in subset:
                # 写 YOLO 标注
                label_name = img_path.stem + ".txt"
                (lbl_out / label_name).write_text(
                    "\n".join(bboxes), encoding="utf-8")
                if copy_images:
                    dst = img_out / img_path.name
                    if not dst.exists():
                        shutil.copy2(img_path, dst)
                count += 1
            stats.append((f"  [{role}]", f"{count} images converted"))

        if not dry_run:
            ds_output.mkdir(parents=True, exist_ok=True)
            (ds_output / "data.yaml").write_text(
                self._build_data_yaml(name), encoding="utf-8")
            log("data.yaml 已生成", dataset=name)

        return stats

    # ── 内部 ──

    @staticmethod
    def _find_images_dir(parent: Path) -> Optional[Path]:
        for name in ("training_images", "testing_images", "images"):
            p = parent / name
            if p.exists():
                return p
        return None

    @staticmethod
    def _parse_csv_images(csv_path: Path) -> List[str]:
        """从 CSV 提取图片名列表."""
        names: List[str] = []
        try:
            with open(csv_path, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if "image" in row:
                        names.append(row["image"].strip())
        except (csv.Error, OSError):
            pass
        return names

    def _parse_csv(self, csv_path: Path) -> Dict[str, List[str]]:
        """解析 CSV, 返回 {image_name: [yolo_bbox_str, ...]}.

        支持两种格式:
          1. image,bounds → bounds 列为空格分隔的 xmin ymin xmax ymax
          2. image,xmin,ymin,xmax,ymax → 分列格式
        """
        result: Dict[str, List[str]] = {}
        try:
            with open(csv_path, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames or []
                for row in reader:
                    img_name = row.get("image", "").strip()
                    if not img_name:
                        continue

                    bboxes: List[str] = []

                    # 格式 2: image,xmin,ymin,xmax,ymax (分列)
                    if all(k in row for k in ("xmin", "ymin", "xmax", "ymax")):
                        try:
                            xmin = float(row["xmin"])
                            ymin = float(row["ymin"])
                            xmax = float(row["xmax"])
                            ymax = float(row["ymax"])
                            bboxes.append(
                                f"0 {xmin:.6f} {ymin:.6f} {xmax:.6f} {ymax:.6f}")
                        except (ValueError, KeyError):
                            pass
                    else:
                        # 格式 1: image,bounds
                        bounds_str = row.get("bounds", "").strip()
                        if not bounds_str:
                            continue
                        parts = bounds_str.replace('"', "").split()
                        for i in range(0, len(parts) - 3, 4):
                            try:
                                xmin = float(parts[i])
                                ymin = float(parts[i + 1])
                                xmax = float(parts[i + 2])
                                ymax = float(parts[i + 3])
                            except (ValueError, IndexError):
                                continue
                            bboxes.append(
                                f"0 {xmin:.6f} {ymin:.6f} {xmax:.6f} {ymax:.6f}")

                    if bboxes:
                        # 同名图片可能有多行 (多目标), 合并追加
                        if img_name in result:
                            result[img_name].extend(bboxes)
                        else:
                            result[img_name] = bboxes
        except (csv.Error, OSError) as e:
            log("CSV 解析异常", path=str(csv_path), error=str(e))
        return result

    def _get_image_size(self, img_path: Path) -> Tuple[float, float]:
        """读取图片尺寸 (width, height)."""
        try:
            from PIL import Image
            with Image.open(img_path) as im:
                return im.size  # (width, height)
        except ImportError:
            return 1.0, 1.0
        except Exception:
            return 1.0, 1.0

    def _match_images(
        self, annotations: Dict[str, List[str]], images_dir: Path,
    ) -> List[Tuple[Path, List[str]]]:
        """配对标注和图片 (递归搜索 images_dir 下所有子目录)."""
        pairs: List[Tuple[Path, List[str]]] = []
        seen: set[str] = set()
        # 搜索父目录下所有子目录 (如 training_images + testing_images)
        parent = images_dir.parent if images_dir.name != images_dir.parent.name else images_dir
        img_map: Dict[str, Path] = {}
        for ext in IMAGE_EXTS:
            for p in parent.rglob(f"*{ext}"):
                img_map[p.name] = p
                img_map[p.stem] = p

        for img_name, bboxes in annotations.items():
            if img_name in seen:
                continue
            seen.add(img_name)
            # 精确匹配
            if img_name in img_map:
                pairs.append((img_map[img_name], bboxes))
                continue
            # stem 匹配
            stem = Path(img_name).stem
            if stem in img_map:
                pairs.append((img_map[stem], bboxes))
                continue
            # 模糊匹配 (名字包含)
            for name, path in img_map.items():
                if img_name in name or name in img_name:
                    pairs.append((path, bboxes))
                    break
        return pairs

    @staticmethod
    def _build_data_yaml(name: str) -> str:
        return (
            f"# {name} — auto-generated by convert_dataset.py\n"
            f"path: ../{name}\n"
            f"train: images/train\n"
            f"val: images/val\n"
            f"test: images/test\n\n"
            f"nc: 1\n"
            f"names: {{0: 'object'}}\n"
        )
