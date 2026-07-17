#!usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :voc.py
# @Project   :XJTU-ODPlatform
# @Function  :Pascal VOC XML → YOLO 归一化 txt 格式转换器. drop 即注册, 无需改其他文件.

from __future__ import annotations

import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from od_platform.common import log
from od_platform.common.string_utils import print_table
from od_platform.data_pipeline.registry import BaseConverter, register_converter

from od_platform.common.paths import IMAGE_EXTS, RANDOM_SEED


@register_converter("voc")
class VOCConverter(BaseConverter):
    """Pascal VOC XML → YOLO 归一化 txt 格式."""

    @property
    def name(self) -> str:
        return "voc"

    # ── detect ──

    def detect(self, raw_dir: Path) -> Optional[List[Dict[str, Any]]]:
        """扫描 raw_dir, 找到所有含 VOC XML 的数据集目录."""
        datasets: List[Dict[str, Any]] = []
        seen: set[str] = set()

        for xml_path in sorted(raw_dir.rglob("*.xml")):
            key = str(xml_path.parent.resolve())
            if key in seen:
                continue
            if not self._is_voc_xml(xml_path):
                continue

            anno_dir = xml_path.parent
            images_dir = self._find_images_dir(anno_dir, raw_dir)
            if images_dir is None:
                continue

            # 收集该目录下的 xml 和图片
            xml_files = sorted(anno_dir.glob("*.xml"))
            paired = self._count_pairs(xml_files, images_dir)
            if paired == 0:
                continue

            seen.add(key)
            dataset_root = images_dir.parent
            datasets.append({
                "name": dataset_root.name,
                "root": dataset_root,
                "images_dir": images_dir,
                "xml_files": xml_files,
                "paired_count": paired,
            })

        return datasets or None

    # ── summarize ──

    def summarize(self, ds_info: Dict[str, Any]) -> Dict[str, Any]:
        """VOC 格式摘要: XML 文件数 + 从 XML 提取的类别."""
        xml_files: List[Path] = ds_info.get("xml_files", [])
        # 抽样前 200 个 XML 提取类别
        names: set[str] = set()
        for xf in xml_files[:200]:
            try:
                tree = ET.parse(xf)
                for obj in tree.getroot().findall("object"):
                    n = obj.findtext("name", "").strip()
                    if n:
                        names.add(n)
            except ET.ParseError:
                pass
        categories = [{"id": i, "name": n} for i, n in enumerate(sorted(names))]
        return {
            "annot_count": len(xml_files),
            "categories": categories,
            "presplit": False,
            "presplit_detail": None,
        }

    # ── convert ──

    def _convert(
        self, ds_info: Dict[str, Any], output_dir: Path,
        split_ratio: Tuple[float, float, float],
        copy_images: bool, dry_run: bool,
    ) -> List[Tuple[str, str]]:
        """VOC → YOLO + 数据集划分."""
        name: str = ds_info["name"]
        images_dir: Path = ds_info["images_dir"]
        xml_files: List[Path] = ds_info["xml_files"]
        ds_output = output_dir / name

        # 配对的 (xml, image_stem) 列表
        pairs: List[Tuple[Path, Path]] = []
        for xml_f in xml_files:
            img_path = self._find_image(xml_f, images_dir)
            if img_path is not None:
                pairs.append((xml_f, img_path))

        if not pairs:
            log("无有效配对, 跳过", dataset=name)
            return []

        # 收集所有类别 (从 XML 中提取)
        categories = self._extract_categories(pairs)
        category_map = {name: i for i, name in enumerate(sorted(categories))}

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
            for xml_f, img_path in subset:
                bboxes = self._parse_boxes(xml_f, category_map)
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
                self._build_data_yaml(name, category_map), encoding="utf-8")
            log("data.yaml 已生成", dataset=name)

        return stats

    # ── 内部工具 ──

    @staticmethod
    def _is_voc_xml(path: Path) -> bool:
        try:
            tree = ET.parse(path)
            root = tree.getroot()
            return root.tag == "annotation" and root.find("object") is not None
        except (ET.ParseError, OSError):
            return False

    @staticmethod
    def _find_images_dir(anno_dir: Path, raw_dir: Path) -> Optional[Path]:
        for c in [anno_dir.parent / "images", raw_dir / "images",
                   anno_dir / "images"]:
            if c.exists() and any(c.iterdir()):
                return c
        return None

    @staticmethod
    def _find_image(xml_path: Path, images_dir: Path) -> Optional[Path]:
        """根据 XML 找到对应的图片文件."""
        # 从 XML 读取 filename
        try:
            tree = ET.parse(xml_path)
            fname = tree.getroot().findtext("filename", "")
        except ET.ParseError:
            fname = ""
        if fname:
            p = images_dir / fname
            if p.exists():
                return p
        # 回退: 按 stem 匹配
        stem = xml_path.stem
        for ext in IMAGE_EXTS:
            p = images_dir / (stem + ext)
            if p.exists():
                return p
        # 再按前缀匹配 (Roboflow 格式: xml 名 = 图片名去掉后缀)
        # G_191_jpg.rf.540e...xml → G_191_jpg.rf.540e...jpg
        raw_stem = stem
        for ext in IMAGE_EXTS:
            candidate = images_dir / (raw_stem + ext)
            if candidate.exists():
                return candidate
        return None

    @staticmethod
    def _count_pairs(xml_files: List[Path], images_dir: Path) -> int:
        count = 0
        for xf in xml_files[:10]:  # 抽样 10 个快速评估
            if VOCConverter._find_image(xf, images_dir):
                count += 1
        return count

    def _extract_categories(self, pairs: List[Tuple[Path, Path]]) -> List[str]:
        names: set[str] = set()
        for xml_f, _ in pairs:
            try:
                tree = ET.parse(xml_f)
                for obj in tree.getroot().findall("object"):
                    n = obj.findtext("name", "").strip()
                    if n:
                        names.add(n)
            except ET.ParseError:
                pass
        return sorted(names)

    def _parse_boxes(self, xml_path: Path, category_map: Dict[str, int]) -> List[str]:
        """从 VOC XML 提取 bbox, 转为 YOLO 归一化格式."""
        lines: List[str] = []
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            size = root.find("size")
            if size is None:
                return lines
            w = float(size.findtext("width", "1"))
            h = float(size.findtext("height", "1"))
        except (ET.ParseError, ValueError, AttributeError):
            return lines

        for obj in root.findall("object"):
            name = obj.findtext("name", "").strip()
            if name not in category_map:
                continue
            bndbox = obj.find("bndbox")
            if bndbox is None:
                continue
            try:
                xmin = float(bndbox.findtext("xmin", "0"))
                ymin = float(bndbox.findtext("ymin", "0"))
                xmax = float(bndbox.findtext("xmax", "0"))
                ymax = float(bndbox.findtext("ymax", "0"))
            except (ValueError, AttributeError):
                continue

            cls_id = category_map[name]
            cx = ((xmin + xmax) / 2) / w
            cy = ((ymin + ymax) / 2) / h
            bw = (xmax - xmin) / w
            bh = (ymax - ymin) / h
            lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        return lines

    @staticmethod
    def _build_data_yaml(name: str, category_map: Dict[str, int]) -> str:
        names = {v: k for k, v in category_map.items()}
        return (
            f"# {name} — auto-generated by convert_dataset.py\n"
            f"path: ../{name}\n"
            f"train: images/train\n"
            f"val: images/val\n"
            f"test: images/test\n\n"
            f"nc: {len(category_map)}\n"
            f"names: {names}\n"
        )
