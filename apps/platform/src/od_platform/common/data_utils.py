import sys as _sys
from pathlib import Path as _Path
from typing import Any, Dict, List

try:
    from . import paths as _paths
    from .logging_utils import log
except ImportError:
    _pkg = _Path(__file__).resolve().parent.parent  # common/ -> od_platform/
    if str(_pkg) not in _sys.path:
        _sys.path.insert(0, str(_pkg))
    from common import paths as _paths
    from common.logging_utils import log


def scan_data_status() -> Dict[str, Any]:
    """扫描 data/ 目录, 返回数据状态摘要。

    Returns:
        {
            "raw_has_files": bool,
            "raw_items": list[str],
            "processed_has_files": bool,
            "processed_dirs": list[str],
            "ready": bool,
        }
    """
    raw_dir = _paths.RAW_DATA_DIR
    proc_dir = _paths.PROCESS_DATA_DIR

    raw_items: List[str] = []
    if raw_dir.exists():
        raw_items = sorted(
            [p.name for p in raw_dir.iterdir() if p.name != ".gitkeep"]
        )

    proc_dirs: List[str] = []
    if proc_dir.exists():
        for p in proc_dir.iterdir():
            if p.is_dir() and p.name != ".gitkeep":
                contents = [f for f in p.iterdir() if f.name != ".gitkeep"]
                if contents:
                    proc_dirs.append(p.name)

    return {
        "raw_has_files": len(raw_items) > 0,
        "raw_items": raw_items,
        "processed_has_files": len(proc_dirs) > 0,
        "processed_dirs": proc_dirs,
        "ready": len(raw_items) > 0 or len(proc_dirs) > 0,
    }


def report_data_status(status: Dict[str, Any]) -> None:
    """根据数据状态, 向用户输出指引。"""
    print()
    print("=" * 60)
    print("  Data Directory Status")
    print("=" * 60)

    if status["ready"]:
        print()
        print("  [INFO] 检测到已有数据:")
        if status["raw_items"]:
            print(f"    raw/       -> {', '.join(status['raw_items'])}")
        if status["processed_dirs"]:
            print(f"    processed/ -> {', '.join(status['processed_dirs'])}")
        print()
        print("  下一步: 运行训练命令或继续准备数据。")
    else:
        print()
        print("  [INFO] data/ 目录为空, 尚未检测到任何数据集。")
        print()
        print("  请按以下结构组织你的数据:")
        print()
        print("    data/")
        print("    ├── raw/                       # 原始数据 (只读)")
        print("    │   ├── images/                #  图片文件")
        print("    │   │   ├── train/")
        print("    │   │   └── val/")
        print("    │   └── labels/                #  YOLO 格式标注")
        print("    │       ├── train/")
        print("    │       └── val/")
        print("    └── processed/                 # 处理后数据")
        print("        └── dataset.yaml           #  由数据流水线生成")
        print()
        print("  准备好数据后, 重新运行 odp init 即可看到数据状态。")

    print("=" * 60)
    log(
        "数据状态探测完成",
        raw_count=len(status["raw_items"]),
        processed_count=len(status["processed_dirs"]),
    )


# ============================================================
# 模块自测
# ============================================================
if __name__ == "__main__":
    status = scan_data_status()
    report_data_status(status)
