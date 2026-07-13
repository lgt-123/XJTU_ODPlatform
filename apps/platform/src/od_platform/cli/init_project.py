"""项目初始化 — 从任意位置一键创建完整目录树。

特性:
- 项目根定位: 走 common.paths (通过 .odp-workspace), 不依赖 CWD
- 幂等: 已存在的目录跳过, 可反复执行
- 自动 .gitkeep: 仅写入真正为空的目录
- 全程日志: 每个目录的创建/跳过状态写入 JSONL 日志文件
- 数据探测: 检查 data/ 目录状态, 告知用户已有数据集或如何组织数据
- 耗时统计: 通过 logging_utils.timed 装饰器记录耗时, 不侵入 init_project() 签名
"""

import sys as _sys
from pathlib import Path as _Path
from typing import List, Tuple

try:
    from ..common import log
    from ..common.data_utils import report_data_status, scan_data_status
    from ..common.logging_utils import timed
    from ..common import paths as _paths
except ImportError:
    _pkg = _Path(__file__).resolve().parent.parent  # cli/ -> od_platform/
    if str(_pkg) not in _sys.path:
        _sys.path.insert(0, str(_pkg))
    from common import log
    from common.data_utils import report_data_status, scan_data_status
    from common.logging_utils import timed
    from common import paths as _paths


# ============================================================
# 核心: 目录初始化 (签名不变)
# ============================================================

@timed
def init_project() -> Tuple[int, int]:
    """创建全部目录, 返回 (新建数, 已存在数)。"""
    created = 0
    existed = 0

    # ── 第一步: 创建目录 ──
    created_paths: List[str] = []
    existed_paths: List[str] = []

    for target in _paths.INIT_DIRS:
        rel = str(target.relative_to(_paths.ROOT_DIR))
        if target.exists():
            existed += 1
            existed_paths.append(rel)
            log("目录已存在, 跳过", dir=rel)
        else:
            target.mkdir(parents=True, exist_ok=True)
            created += 1
            created_paths.append(rel)
            log("目录已创建", dir=rel)

    # ── 第二步: 写入 .gitkeep ──
    for target in _paths.GITKEEP_DIRS:
        gitkeep = target / ".gitkeep"
        if not gitkeep.exists():
            gitkeep.write_text("", encoding="utf-8")
            log(".gitkeep 已写入", dir=str(target.relative_to(_paths.ROOT_DIR)))

    # ── 第三步: 分组打印报告 ──
    if created_paths:
        print("\n  [NEW] 以下目录已创建:")
        for p in created_paths:
            print(f"    +  {p}/")

    if existed_paths:
        print(f"\n  [OK] 以下目录已存在 (共 {existed} 个):")
        for p in existed_paths:
            print(f"       {p}/")

    if not created_paths:
        print("\n  [OK] 所有目录均已存在, 无需创建。")

    return created, existed


# ============================================================
# 主流程
# ============================================================

def main() -> None:
    print(f"项目根: {_paths.ROOT_DIR}\n")
    log("项目初始化开始")

    created, existed = init_project()

    print(f"\n  合计: 新建 {created}, 已存在 {existed}, 总计 {len(_paths.INIT_DIRS)}")
    log("项目目录初始化完成", created=created, existed=existed)

    # 数据状态探测
    status = scan_data_status()
    report_data_status(status)


if __name__ == "__main__":
    main()
