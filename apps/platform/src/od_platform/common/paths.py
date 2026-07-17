from pathlib import Path
from typing import Final, Optional, Tuple

# ── 共享常量 ──
RANDOM_SEED: Final[int] = 42
IMAGE_EXTS: Final[Tuple[str, ...]] = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

# ── 工作区标记文件名 ──
WORKSPACE_MARKER: Final[str] = ".odp-workspace"


def _find_workspace_root(
    start: Optional[Path] = None,
    markers: Tuple[str, ...] = (WORKSPACE_MARKER,),
) -> Path:
    """从 start 位置沿目录树向上查找, 返回第一个包含 marker 文件的目录.

    Args:
        start:   查找起点, 默认取本文件的父目录.
        markers: 标记文件名元组, 命中任意一个即停止.

    Returns:
        项目根目录路径.

    Raises:
        FileNotFoundError: 遍历到文件系统根仍未找到标记文件.
    """
    if start is None:
        start = Path(__file__).resolve().parent
    current = start.resolve()
    if current.is_file():
        current = current.parent
    for parent in (current, *current.parents):
        for marker in markers:
            if (parent / marker).exists():
                return parent
    raise FileNotFoundError(
        f"找不到 workspace marker 文件 {markers}, "
        f"请确认仓库根存在 {WORKSPACE_MARKER} 文件"
    )


# ── 项目根目录 ──
ROOT_DIR: Final[Path] = _find_workspace_root()

# ── 端的根目录 (核心引擎目录) ──
APP_DIR:  Final[Path] = ROOT_DIR / "apps" / "platform"
SRC_DIR:  Final[Path] = APP_DIR / "src" / "od_platform"

# ── 共享资产 ──
DATA_DIR:    Final[Path] = ROOT_DIR / "data"
MODELS_DIR:  Final[Path] = ROOT_DIR / "models"
RUNS_DIR:    Final[Path] = ROOT_DIR / "runs"
DOC_DIR:     Final[Path] = ROOT_DIR / "docs"
SCRIPTS_DIR: Final[Path] = ROOT_DIR / "scripts"
TESTS_DIR:   Final[Path] = ROOT_DIR / "tests"

# ── 数据集子目录 ──
RAW_DATA_DIR:     Final[Path] = DATA_DIR / "raw"      # 原始数据, 只读, 绝不就地修改
PROCESS_DATA_DIR: Final[Path] = DATA_DIR / "processed" # 处理后数据, 含 train/val/test 划分

# ── 模型子目录 ──
PRETRAINED_MODELS_DIR: Final[Path] = MODELS_DIR / "pretrained" # 下载的预训练权重 (输入)
TRAINED_MODELS_DIR:    Final[Path] = MODELS_DIR / "trained"    # 训练产出权重 (产物)

# ── 端私有资产 ──
CONFIG_DIR:    Final[Path] = APP_DIR / "configs"
LOGGING_DIR:   Final[Path] = APP_DIR / "logging"
UNIT_TEST_DIR: Final[Path] = APP_DIR / "tests"
CLI_DIR:       Final[Path] = SRC_DIR / "cli"
COMMON_DIR:    Final[Path] = SRC_DIR / "common"

# ── 端业务子系统 ──
PIPELINE_DIR:   Final[Path] = SRC_DIR / "data_pipeline"
QUALITY_DIR:    Final[Path] = SRC_DIR / "data_quality"
CONFIG_MOD_DIR: Final[Path] = SRC_DIR / "config"
TRAINING_DIR:   Final[Path] = SRC_DIR / "training"
INFERENCE_DIR:  Final[Path] = SRC_DIR / "inference"
VIZ_DIR:        Final[Path] = SRC_DIR / "visualization"
FEATURES_DIR:   Final[Path] = SRC_DIR / "features"
DEEPSEEK_DIR:   Final[Path] = SRC_DIR / "deepseek"

# ── 占位端 ──
WEB_BACKEND_DIR: Final[Path] = ROOT_DIR / "apps" / "web-backend"
DESKTOP_DIR:     Final[Path] = ROOT_DIR / "apps" / "desktop"

# ── 项目配置文件路径 ──
PYPROJECT_FILE: Final[Path] = ROOT_DIR / "pyproject.toml"
WORKSPACE_FILE: Final[Path] = ROOT_DIR / WORKSPACE_MARKER

# ── 工具元数据目录 ──
# 业务工具(train/val/inference)的日志 → LOGGING_DIR, 会被 reset 清理
# 元工具(reset/doctor)的日志 → META_LOGGING_DIR, 审计追踪, 永不被 reset 清理
META_DIR:         Final[Path] = ROOT_DIR / ".odp-meta"
META_LOGGING_DIR: Final[Path] = META_DIR / "logs"

# ── 运行时目录 (odp init 创建, 不在 git 中跟随) ──
RUNTIME_DIRS: Final[Tuple[Path, ...]] = (
    RAW_DATA_DIR,
    PROCESS_DATA_DIR,
    PRETRAINED_MODELS_DIR,
    TRAINED_MODELS_DIR,
    RUNS_DIR,
    LOGGING_DIR,
    META_LOGGING_DIR,       # 工具元数据审计日志 (reset 永远不碰这里)
)

# ── 代码目录 (git clone 时自然出生, init 不碰) ──
CODE_DIRS: Final[Tuple[Path, ...]] = (
    SCRIPTS_DIR,
    DOC_DIR,
    TESTS_DIR,
    CONFIG_DIR,
    UNIT_TEST_DIR,
    COMMON_DIR,
    PIPELINE_DIR,
    QUALITY_DIR,
    CONFIG_MOD_DIR,
    TRAINING_DIR,
    INFERENCE_DIR,
    VIZ_DIR,
    FEATURES_DIR,
    DEEPSEEK_DIR,
    CLI_DIR,
    WEB_BACKEND_DIR,
    DESKTOP_DIR,
)

# ── 需要 .gitkeep 的空目录 ──
GITKEEP_DIRS: Final[Tuple[Path, ...]] = RUNTIME_DIRS

# ── 对外暴露: 初始化目录列表 (odp init 命令消费, 仅运行时目录) ──
INIT_DIRS: Final[Tuple[Path, ...]] = RUNTIME_DIRS

# ── reset 专用: 可安全清理的运行时产物目录 ──
# 和 INIT_DIRS 的关键差异: reset 只删可再生产物, 绝不碰代码/文档/原始数据/预训练权重
RESET_DIRS: Final[Tuple[Path, ...]] = (
    PROCESS_DATA_DIR,       # 派生数据集 (可由流水线重新生成)
    RUNS_DIR,               # 训练运行产物
    TRAINED_MODELS_DIR,     # 训练产出权重 (重训可恢复)
    LOGGING_DIR,            # 业务运行时日志
    # 注意: RAW_DATA_DIR / PRETRAINED_MODELS_DIR 不在其中 —— 是用户珍贵的输入资产
)

# ── 绝对保护目录 —— reset 永远不能删除这些 ──
# 这是最后一道安全网: 即使 RESET_DIRS 被写错, reset 也会拒绝删除受保护目录
PROTECTED_DIRS: Final[Tuple[Path, ...]] = (
    ROOT_DIR,
    ROOT_DIR / "apps",
    APP_DIR,
    APP_DIR / "src",
    SCRIPTS_DIR,
    DOC_DIR,
    TESTS_DIR,
    CONFIG_DIR,
    UNIT_TEST_DIR,
    ROOT_DIR / ".git",
    ROOT_DIR / ".odp-workspace",
    ROOT_DIR / "data" / "pending_annotation",   # 待标注数据, 用户资产
    META_DIR,
    META_LOGGING_DIR,
)

from typing import List  # noqa: E402


def is_protected(path: Path) -> bool:
    """路径是否受保护 (任一满足即受保护):

    1. 路径本身在 PROTECTED_DIRS 中
    2. 路径是某个 PROTECTED_DIRS 成员的祖先目录
       (例如 ROOT_DIR 是 SCRIPTS_DIR 的祖先——删 ROOT_DIR 就连带删了 SCRIPTS_DIR)
    """
    path = path.resolve(strict=False)
    for protected in PROTECTED_DIRS:
        protected_resolved = protected.resolve(strict=False)
        if path == protected_resolved:
            return True
        if protected_resolved.is_relative_to(path):
            return True
    return False
