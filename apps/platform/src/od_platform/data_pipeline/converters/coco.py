#!usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :coco.py
# @Project   :XJTU-ODPlatform
# @Function  :COCO JSON → YOLO 归一化 txt 格式转换器.

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from od_platform.common import log
from od_platform.common.string_utils import print_table
from od_platform.data_pipeline.registry import BaseConverter, register_converter

from od_platform.common.paths import IMAGE_EXTS, RANDOM_SEED


@register_converter("coco")
class COCOConverter(BaseConverter):
    """COCO JSON → YOLO 归一化 txt 格式."""

    @property
    def name(self) -> str:
        return "coco"

    # ── detect ──

    def detect(self, raw_dir: Path) -> Optional[List[Dict[str, Any]]]:
        """扫描 raw_dir, 找到所有含 COCO JSON 的数据集."""
        datasets: List[Dict[str, Any]] = []
        seen: set[str] = set()

        for json_path in sorted(raw_dir.rglob("*.json")):
            key = str(json_path.parent.resolve())
            if key in seen:
                continue
            if not self._is_coco(json_path):
                continue

            anno_dir = json_path.parent
            images_dir = self._find_images_dir(anno_dir, raw_dir)
            if images_dir is None:
                continue

            all_annos = sorted(
                p for p in anno_dir.glob("*.json")
                if self._is_coco(p)
            )
            dataset_root = images_dir.parent
            seen.add(key)
            datasets.append({
                "name": dataset_root.name,
                "root": dataset_root,
                "images_dir": images_dir,
                "annotations": all_annos,
            })

        return datasets or None

    # ── summarize ──

    def summarize(self, ds_info: Dict[str, Any]) -> Dict[str, Any]:
        """COCO 格式摘要: 标注文件数 + 类别 + 预分割信息."""
        import json
        anno_files: List[Path] = ds_info.get("annotations", [])
        categories: List[Dict] = []
        presplit = None
        presplit_detail = None

        if anno_files:
            with open(anno_files[0], encoding="utf-8") as f:
                categories = json.load(f).get("categories", [])
            if hasattr(self, '_infer_split_role'):
                roles = self._infer_split_role(anno_files)
                presplit = all(r != "unknown" for _, r in roles)
                if presplit:
                    presplit_detail = []
                    for ap, role in roles:
                        with open(ap, encoding="utf-8") as f:
                            cnt = len(json.load(f).get("images", []))
                        presplit_detail.append((role, ap.name, cnt))

        return {
            "annot_count": len(anno_files),
            "categories": [{"id": c["id"], "name": c["name"]} for c in categories],
            "presplit": presplit,
            "presplit_detail": presplit_detail,
        }

    # ── convert ──

    def _convert(
        self, ds_info: Dict[str, Any], output_dir: Path,
        split_ratio: Tuple[float, float, float],
        copy_images: bool, dry_run: bool,
    ) -> List[Tuple[str, str]]:
        """COCO → YOLO + 数据集划分."""
        name: str = ds_info["name"]
        images_dir: Path = ds_info["images_dir"]
        anno_files: List[Path] = ds_info["annotations"]
        ds_output = output_dir / name

        categories: List[Dict] = []
        if anno_files:
            with open(anno_files[0], encoding="utf-8") as f:
                categories = json.load(f).get("categories", [])

        split_roles = self._infer_split_role(anno_files)
        has_presplit = all(r != "unknown" for _, r in split_roles)
        stats: List[Tuple[str, str]] = []

        if has_presplit:
            stats = self._convert_presplit(
                split_roles, images_dir, ds_output, categories, copy_images, dry_run)
        else:
            stats = self._convert_auto_split(
                anno_files[0], images_dir, ds_output, categories,
                split_ratio, copy_images, dry_run)

        if not dry_run:
            ds_output.mkdir(parents=True, exist_ok=True)
            (ds_output / "data.yaml").write_text(
                self._build_data_yaml(name, categories), encoding="utf-8")
            log("data.yaml 已生成", dataset=name)

        return stats

    # ── 内部工具 ──

    @staticmethod
    def _find_images_dir(anno_dir: Path, raw_dir: Path) -> Optional[Path]:
        for c in [anno_dir / "images", anno_dir.parent / "images",
                   anno_dir.parent.parent / "images", raw_dir / "images"]:
            if c.exists() and any(c.iterdir()):
                return c
        return None

    @staticmethod
    def _is_coco(path: Path) -> bool:
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            return all(k in data for k in ("images", "annotations", "categories"))
        except (json.JSONDecodeError, OSError):
            return False

    def _infer_split_role(self, anno_files: List[Path]) -> List[Tuple[Path, str]]:
        roles: List[Tuple[Path, str]] = []
        for p in anno_files:
            n = p.stem.lower()
            if "train" in n:       roles.append((p, "train"))
            elif "val" in n or "valid" in n: roles.append((p, "val"))
            elif "test" in n:      roles.append((p, "test"))
            else:                  roles.append((p, "unknown"))
        unknowns = [(p, r) for p, r in roles if r == "unknown"]
        knowns = [(p, r) for p, r in roles if r != "unknown"]
        if unknowns:
            sized = []
            for p, _ in unknowns:
                try:
                    with open(p, encoding="utf-8") as f:
                        sized.append((p, len(json.load(f).get("images", []))))
                except (json.JSONDecodeError, OSError):
                    sized.append((p, 0))
            sized.sort(key=lambda x: x[1], reverse=True)
            queue = [r for r in ["train", "val", "test"]
                     if r not in {r for _, r in knowns}]
            for (p, _), role in zip(sized, queue):
                knowns.append((p, role))
        return knowns

    def _convert_presplit(self, split_roles, images_dir, ds_output,
                          categories, copy_images, dry_run):
        stats = []
        for anno_path, role in split_roles:
            img_out = ds_output / "images" / role
            lbl_out = ds_output / "labels" / role
            if dry_run:
                with open(anno_path, encoding="utf-8") as f:
                    n = len(json.load(f).get("images", []))
                stats.append((f"  [{role}]", f"{n} images (dry-run)"))
            else:
                n = self._coco_to_yolo(anno_path, images_dir, img_out, lbl_out, copy_images)
                stats.append((f"  [{role}]", f"{n} images converted"))
        return stats

    def _convert_auto_split(self, anno_path, images_dir, ds_output,
                            categories, split_ratio, copy_images, dry_run):
        stats = []
        with open(anno_path, encoding="utf-8") as f:
            coco = json.load(f)
        all_imgs = coco["images"][:]
        random.shuffle(all_imgs)
        n = len(all_imgs)
        n_train = int(n * split_ratio[0])
        n_val = int(n * split_ratio[1])
        splits = {
            "train": all_imgs[:n_train],
            "val": all_imgs[n_train:n_train + n_val],
            "test": all_imgs[n_train + n_val:],
        }
        ann_by_img: Dict[int, List] = {}
        for ann in coco.get("annotations", []):
            ann_by_img.setdefault(ann["image_id"], []).append(ann)

        for role in ("train", "val", "test"):
            img_out = ds_output / "images" / role
            lbl_out = ds_output / "labels" / role
            subset = splits[role]
            if dry_run:
                stats.append((f"  [{role}]", f"{len(subset)} images (dry-run)"))
                continue
            count = self._split_write(subset, ann_by_img, images_dir, img_out, lbl_out, copy_images)
            stats.append((f"  [{role}]", f"{count} images converted"))
        return stats

    @staticmethod
    def _split_write(subset, ann_by_img, images_dir, img_out, lbl_out, copy_images) -> int:
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        count = 0
        for info in subset:
            src = images_dir / info["file_name"]
            if not src.exists():
                continue
            w, h = info["width"], info["height"]
            lines = [
                f"{a['category_id']} "
                f"{(a['bbox'][0]+a['bbox'][2]/2)/w:.6f} "
                f"{(a['bbox'][1]+a['bbox'][3]/2)/h:.6f} "
                f"{a['bbox'][2]/w:.6f} {a['bbox'][3]/h:.6f}"
                for a in ann_by_img.get(info["id"], [])
            ]
            (lbl_out / (Path(info["file_name"]).stem + ".txt")).write_text(
                "\n".join(lines), encoding="utf-8")
            dst = img_out / info["file_name"]
            if copy_images and not dst.exists():
                shutil.copy2(src, dst)
            count += 1
        return count

    @staticmethod
    def _coco_to_yolo(coco_path, images_dir, img_out, lbl_out, copy_images) -> int:
        with open(coco_path, encoding="utf-8") as f:
            coco = json.load(f)
        img_map = {img["id"]: img for img in coco["images"]}
        ann_map: Dict[int, List] = {}
        for ann in coco.get("annotations", []):
            ann_map.setdefault(ann["image_id"], []).append(ann)
        converted = 0
        for img_id, info in img_map.items():
            src = images_dir / info["file_name"]
            if not src.exists():
                continue
            w, h = info["width"], info["height"]
            lines = [
                f"{a['category_id']} "
                f"{(a['bbox'][0]+a['bbox'][2]/2)/w:.6f} "
                f"{(a['bbox'][1]+a['bbox'][3]/2)/h:.6f} "
                f"{a['bbox'][2]/w:.6f} {a['bbox'][3]/h:.6f}"
                for a in ann_map.get(img_id, [])
            ]
            lbl_out.mkdir(parents=True, exist_ok=True)
            (lbl_out / (Path(info["file_name"]).stem + ".txt")).write_text(
                "\n".join(lines), encoding="utf-8")
            if copy_images:
                img_out.mkdir(parents=True, exist_ok=True)
                dst = img_out / info["file_name"]
                if not dst.exists():
                    shutil.copy2(src, dst)
            converted += 1
        return converted

    @staticmethod
    def _build_data_yaml(name: str, categories: List[Dict]) -> str:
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
