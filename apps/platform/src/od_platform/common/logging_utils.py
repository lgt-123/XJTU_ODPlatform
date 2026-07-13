import json
import logging
import platform as _platform
import sys
import time as _time
from datetime import datetime, timezone
from functools import wraps as _wraps
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# ── Windows 终端 UTF-8 编码 ──
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")   # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8")   # type: ignore[attr-defined]
    except AttributeError:
        pass

# ── colorlog 为可选依赖, 缺失时回退到无颜色输出 ──
try:
    from colorlog import ColoredFormatter

    _HAS_COLORLOG = True
except ImportError:
    _HAS_COLORLOG = False

ROOT_LOGGER_NAME: str = "od_platform"

# ── 自给自足: 查找日志输出目录 ──
_MARKER: str = ".odp-workspace"


def _find_root() -> Path:
    """沿目录树向上查找 .odp-workspace, 返回项目根。"""
    start = Path(__file__).resolve().parent
    for parent in (start, *start.parents):
        if (parent / _MARKER).exists():
            return parent
    raise FileNotFoundError(f"找不到 {_MARKER} 文件")


_LOGGING_DIR: Path = _find_root() / "apps" / "platform" / "logging"

# ── JSONL 日志文件路径 (模块级缓存) ──
_LOG_FILE: Optional[Path] = None


# ============================================================
# 1. 标准 logging 基础设施
# ============================================================

def get_logger(
    base_path: Optional[Path] = None,
    log_type: str = "general",
    model_name: Optional[str] = None,
    temp_log: bool = False,
    encoding: str = "utf-8",
    log_level: int = logging.INFO,
    logger_name: str = ROOT_LOGGER_NAME,
) -> logging.Logger:
    """装配并返回根 logger (handler 只挂载一次)。

    Args:
        base_path:  日志输出目录, 默认取 LOGGING_DIR.
        log_type:   日志子目录名, 如 "train", "inference".
        model_name: 模型名称, 可选, 用于文件名.
        temp_log:   临时日志, 文件名加 "temp" 前缀.
        encoding:   文件编码.
        log_level:  日志级别.
        logger_name: logger 名称.

    Returns:
        配置好的 logging.Logger 实例.
    """
    logger = logging.getLogger(logger_name)
    if logger.handlers:
        return logger

    logger.setLevel(log_level)
    logger.propagate = False

    if base_path is None:
        base_path = _LOGGING_DIR
    log_dir = base_path / log_type
    log_dir.mkdir(parents=True, exist_ok=True)

    # 构造日志文件名
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:21]
    prefix = "temp" if temp_log else log_type.replace("_", "-")
    parts = [prefix, timestamp]
    if model_name:
        safe_model = "".join(c if c.isalnum() or c in "_-" else "_" for c in model_name)
        parts.append(safe_model)
    log_file = log_dir / ("_".join(parts) + ".log")

    # 文件 Handler
    file_fmt = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)-8s - "
            "%(filename)s:%(lineno)d - %(funcName)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(log_file, encoding=encoding)
    fh.setLevel(log_level)
    fh.setFormatter(file_fmt)
    logger.addHandler(fh)

    # 控制台 Handler
    if _HAS_COLORLOG:
        console_fmt = ColoredFormatter(
            "%(log_color)s%(asctime)s%(reset)s "
            "%(log_color)s[%(levelname)-8s]%(reset)s "
            "%(cyan)s%(filename)-25s%(reset)s:"
            "%(blue)s%(lineno)-4d%(reset)s "
            "%(log_color)s│ %(message)s%(reset)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            log_colors={
                "DEBUG": "white",
                "INFO": "green",
                "WARNING": "yellow",
                "ERROR": "red",
                "CRITICAL": "bold_red,bg_white",
            },
            style="%",
        )
    else:
        console_fmt = logging.Formatter(
            fmt="%(asctime)s [%(levelname)-8s] %(filename)s:%(lineno)d │ %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(log_level)
    ch.setFormatter(console_fmt)
    logger.addHandler(ch)

    logger.info("=" * 60)
    logger.info("日志系统初始化完成")
    logger.info("运行环境: %s %s", _platform.system(), _platform.release())
    logger.info("阶段类型: %s", log_type)
    logger.info("日志文件: %s", log_file)
    logger.info("日志级别: %s", logging.getLevelName(log_level))
    logger.info("模型名称: %s", model_name or "无")
    logger.info("=" * 60)

    return logger


# ============================================================
# 2. 便捷函数 — log / tail / log_path
# ============================================================

def _ensure_jsonl_file() -> Path:
    """确保当日 JSONL 日志文件存在, 返回路径。"""
    global _LOG_FILE
    if _LOG_FILE is not None:
        return _LOG_FILE
    today = datetime.now().strftime("%Y-%m-%d")
    _LOGGING_DIR.mkdir(parents=True, exist_ok=True)
    _LOG_FILE = _LOGGING_DIR / f"{today}.jsonl"
    return _LOG_FILE


def log(step: str, **kwargs: Any) -> Dict[str, Any]:
    """记录一步操作 — 三路输出: JSONL + .log 文件 + 终端。

    Args:
        step: 操作描述, 如 "数据接入", "训练完成".
        **kwargs: 附加键值对.

    Returns:
        写入的完整日志条目字典.
    """
    # 1. JSONL: 结构化, 可查询
    entry: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "step": step,
    }
    entry.update(kwargs)

    jsonl_file = _ensure_jsonl_file()
    with open(jsonl_file, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # 2. 标准 logging: 终端 (彩色/格式化) + .log 文件
    extras = " | ".join(f"{k}={v}" for k, v in kwargs.items())
    msg = f"[OP] {step}"
    if extras:
        msg += f"  ({extras})"
    _logger = get_logger()
    _logger.info(msg)

    return entry


def tail(n: int = 10) -> List[Dict[str, Any]]:
    """返回最近 n 条 JSONL 日志, 按时间升序排列。"""
    log_file = _ensure_jsonl_file()
    if not log_file.exists():
        return []

    entries: List[Dict[str, Any]] = []
    with open(log_file, encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                entries.append(json.loads(stripped))
    return entries[-n:]


def log_path() -> Path:
    """返回当日 JSONL 日志文件的完整路径。"""
    return _ensure_jsonl_file()


# ============================================================
# 3. 耗时统计装饰器 (不修改被装饰函数签名, 满足需求 3)
# ============================================================

def timed(func: Callable[..., Any]) -> Callable[..., Any]:
    """装饰器: 自动记录函数执行耗时。

    用法:
        @timed
        def init_project() -> Tuple[int, int]:
            ...

    输出:
        [OP] init_project 执行耗时  (seconds=0.007)

    不侵入被装饰函数的签名与返回值。
    """

    @_wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = _time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            elapsed = _time.perf_counter() - start
            log(
                f"{func.__name__} 执行耗时",
                seconds=f"{elapsed:.3f}",
            )

    return wrapper


# ============================================================
# 模块自测
# ============================================================
if __name__ == "__main__":
    logger = get_logger(log_type="log_test", temp_log=True)
    logger.debug("这是 DEBUG (默认 INFO 级别看不到)")
    logger.info("这是 INFO")
    logger.warning("这是 WARNING")
    logger.error("这是 ERROR")

    log("便捷日志测试", module="logging_utils", status="ok")

    @timed
    def _demo_timed() -> None:
        _time.sleep(0.05)

    _demo_timed()

    print(f"\nJSONL 日志: {log_path()}")
    print(f"最近 3 条: {len(tail(3))} 条记录")
