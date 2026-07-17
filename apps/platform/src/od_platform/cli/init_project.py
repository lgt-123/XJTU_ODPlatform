"""项目初始化 — 一键创建运行时目录 + 数据状态检测.

只管理运行时目录 (RUNTIME_DIRS): data/, models/, runs/, logging/.
代码目录随 git clone 自然出生, init 不碰.
"""

import sys as _sys
from pathlib import Path as _Path
from typing import Any, Dict, List, Tuple

try:
    from ..common import log
    from ..common.logging_utils import get_logger
    from ..common.performance_utils import time_it
    from ..common import paths as _paths
except ImportError:
    _pkg = _Path(__file__).resolve().parent.parent  # cli/ -> od_platform/
    if str(_pkg) not in _sys.path:
        _sys.path.insert(0, str(_pkg))
    from common import log  # type: ignore[import-not-found]
    from common.logging_utils import get_logger  # type: ignore[import-not-found]
    from common.performance_utils import time_it  # type: ignore[import-not-found]
    from common import paths as _paths  # type: ignore[import-not-found]

_console = get_logger(logger_name="od_platform.init")


# ============================================================
# 1. 目录初始化
# ============================================================

@time_it
def init_project() -> Tuple[int, int]:
    """创建全部运行时目录, 返回 (新建数, 已存在数)."""
    created = 0
    existed = 0
    created_paths: List[str] = []

    for target in _paths.INIT_DIRS:
        rel = str(target.relative_to(_paths.ROOT_DIR))
        if target.exists():
            existed += 1
            log("目录已存在, 跳过", dir=rel)
        else:
            target.mkdir(parents=True, exist_ok=True)
            created += 1
            created_paths.append(rel)
            log("目录已创建", dir=rel)

    for target in _paths.GITKEEP_DIRS:
        gitkeep = target / ".gitkeep"
        if not gitkeep.exists():
            gitkeep.write_text("", encoding="utf-8")
            log(".gitkeep 已写入", dir=str(target.relative_to(_paths.ROOT_DIR)))

    if created_paths:
        _console.info("[NEW] 新建目录:")
        for p in created_paths:
            _console.info(f"  +  {p}/")

    return created, existed


# ============================================================
# 2. 数据状态检测
# ============================================================

@time_it
def _scan_data_status() -> Dict[str, Any]:
    """扫描 data/ 目录, 返回数据状态摘要."""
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


def _report_data_status(status: Dict[str, Any]) -> None:
    """根据数据状态, 向用户输出指引."""
    _console.info("=" * 60)
    _console.info("  Data Directory Status")
    _console.info("=" * 60)

    if status["ready"]:
        _console.info("检测到已有数据:")
        if status["raw_items"]:
            _console.info(f"  raw/       -> {', '.join(status['raw_items'])}")
        if status["processed_dirs"]:
            _console.info(f"  processed/ -> {', '.join(status['processed_dirs'])}")
        _console.info("下一步: 运行训练命令或继续准备数据.")
    else:
        _console.info("data/ 目录为空, 尚未检测到任何数据集.")
        _console.info("请按以下结构组织你的数据:")
        _console.info("  data/")
        _console.info("  ├── raw/                       # 原始数据 (只读)")
        _console.info("  │   ├── images/                #  图片文件")
        _console.info("  │   │   ├── train/")
        _console.info("  │   │   └── val/")
        _console.info("  │   └── labels/                #  YOLO 格式标注")
        _console.info("  │       ├── train/")
        _console.info("  │       └── val/")
        _console.info("  └── processed/                 # 处理后数据")
        _console.info("      └── dataset.yaml           #  由数据流水线生成")
        _console.info("准备好数据后, 重新运行 odp init 即可看到数据状态.")

    _console.info("=" * 60)
    log(
        "数据状态探测完成",
        raw_count=len(status["raw_items"]),
        processed_count=len(status["processed_dirs"]),
    )


# ============================================================
# 主流程
# ============================================================

def main() -> None:
    _console.info(f"项目根: {_paths.ROOT_DIR}")
    log("项目初始化开始")

    created, existed = init_project()
    _console.info(f"合计: 新建 {created}, 已存在 {existed}, "
                  f"总计 {len(_paths.INIT_DIRS)}")
    log("项目目录初始化完成", created=created, existed=existed)

    status = _scan_data_status()
    _report_data_status(status)


if __name__ == "__main__":
    main()
