from pathlib import Path
from typing import Final, Optional, Tuple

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

# ── 需要 .gitkeep 保持的空目录 ──
GITKEEP_DIRS: Final[Tuple[Path, ...]] = (
    RAW_DATA_DIR,
    PROCESS_DATA_DIR,
    PRETRAINED_MODELS_DIR,
    TRAINED_MODELS_DIR,
    RUNS_DIR,
    LOGGING_DIR,
)

# ── 对外暴露: 初始化目录列表 (odp init 命令消费) ──
INIT_DIRS: Final[Tuple[Path, ...]] = (
    RAW_DATA_DIR,
    PROCESS_DATA_DIR,
    PRETRAINED_MODELS_DIR,
    TRAINED_MODELS_DIR,
    RUNS_DIR,
    SCRIPTS_DIR,
    DOC_DIR,
    TESTS_DIR,
    CONFIG_DIR,
    LOGGING_DIR,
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
