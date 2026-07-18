"""CLI 命令入口 — Typer 应用定义.

设计原则:
- 模块级只 import typer, 不拖全量依赖.
- 命令内部延迟导入, 每种命令调对应的工具模块.
- 统一 import 回退: 已安装走相对导入, 未安装走 sys.path.
- 全部输出通过 get_logger(), 零 typer.echo / print.
"""

import sys as _sys
from pathlib import Path as _Path
from typing import Optional, Tuple

import typer

app = typer.Typer(
    name="odp",
    help="ODPlatform CLI — 目标检测平台命令行工具",
    no_args_is_help=True,
)

_PKG_DIR = str(_Path(__file__).resolve().parent.parent)


def _ensure_path() -> None:
    if _PKG_DIR not in _sys.path:
        _sys.path.insert(0, _PKG_DIR)


def _get_log():
    try:
        from od_platform.common.logging_utils import get_logger
    except ImportError:
        _ensure_path()
        from common.logging_utils import get_logger  # type: ignore[import-not-found, no-redef]
    return get_logger(logger_name="od_platform.cli")


def _scan_untagged(copy_to_pending: bool = False, dry_run: bool = False) -> None:
    """扫描 raw/ 下无标注的图片, 可复制到 pending_annotation/."""
    import csv  # noqa: F811
    import json  # noqa: F811
    import shutil

    try:
        from ..common.logging_utils import get_logger as _get
        from ..common.paths import RAW_DATA_DIR
    except ImportError:
        _ensure_path()
        from common.logging_utils import get_logger as _get  # type: ignore[import-not-found, no-redef]
        from common.paths import RAW_DATA_DIR  # type: ignore[import-not-found, no-redef]

    _log = _get(logger_name="od_platform.data")
    pending_dir = RAW_DATA_DIR.parent / "pending_annotation"
    total_found = 0

    for dataset_dir in sorted(RAW_DATA_DIR.iterdir()):
        if not dataset_dir.is_dir() or dataset_dir.name.startswith("."):
            continue
        img_dirs = (list(dataset_dir.rglob("images")) +
                    list(dataset_dir.rglob("training_images")) +
                    list(dataset_dir.rglob("testing_images")))
        for img_dir in img_dirs:
            all_imgs = {p.name for p in img_dir.glob("*")
                        if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}}
            annotated: set[str] = set()
            # COCO JSON
            for jf in img_dir.parent.rglob("*.json"):
                if "_annotations" in jf.name.lower():
                    try:
                        with open(jf, encoding='utf-8') as fh:
                            data = json.load(fh)
                        annotated.update(
                            img['file_name'] for img in data.get('images', []))
                    except Exception:
                        pass
            # CSV
            for cf in img_dir.parent.glob("*.csv"):
                try:
                    with open(cf, encoding='utf-8', errors='replace') as fh:
                        for row in csv.DictReader(fh):
                            if row and 'image' in row:
                                annotated.add(row['image'].strip())
                except Exception:
                    pass
            # YOLO labels
            for lbl_d in img_dir.parent.rglob("labels"):
                for txt in lbl_d.rglob("*.txt"):
                    if txt.stat().st_size > 0:
                        for p in img_dir.glob(f"{txt.stem}.*"):
                            if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
                                annotated.add(p.name)

            no_label = all_imgs - annotated
            if not no_label:
                continue
            _log.info(f"{img_dir.relative_to(RAW_DATA_DIR.parent)}: "
                      f"{len(all_imgs)} 图片, {len(no_label)} 无标注")
            total_found += len(no_label)
            if copy_to_pending and not dry_run:
                dst = pending_dir / img_dir.relative_to(RAW_DATA_DIR.parent)
                dst.mkdir(parents=True, exist_ok=True)
                for name in sorted(no_label):
                    src = img_dir / name
                    if src.exists() and not (dst / name).exists():
                        shutil.copy2(str(src), str(dst / name))
                _log.info(f"  -> 已复制到 {dst}")

    if total_found == 0:
        return
    if not copy_to_pending:
        _log.info(f"共 {total_found} 张无标注图片. "
                  f"加 --copy-untagged 复制到 pending_annotation/")
    elif not dry_run:
        _log.info(f"共复制 {total_found} 张到 pending_annotation/")


# ============================================================
# 命令
# ============================================================

@app.command()
def version() -> None:
    """打印当前版本号."""
    try:
        from .. import __version__
    except ImportError:
        _ensure_path()
        from common._version import __version__  # type: ignore[import-not-found, no-redef]
    _log = _get_log()
    _log.info(f"ODPlatform v{__version__}")


@app.command()
def check() -> None:
    """环境自检: Python / PyTorch / YOLO / 依赖版本."""
    try:
        from ..common.system_utils import print_system_info
    except ImportError:
        _ensure_path()
        from common.system_utils import print_system_info  # type: ignore[import-not-found, no-redef]
    print_system_info()


@app.command()
def init() -> None:
    """初始化项目运行时目录 (幂等)."""
    try:
        from ..cli.init_project import main as init_main
    except ImportError:
        _ensure_path()
        from cli.init_project import main as init_main  # type: ignore[import-not-found, no-redef]
    init_main()


@app.command(name="log")
def log_cmd(
    n: int = typer.Option(10, "--lines", "-n", help="最近 N 条"),
) -> None:
    """查看最近 N 条开发日志."""
    try:
        from ..common.logging_utils import log_path, tail
    except ImportError:
        _ensure_path()
        from common.logging_utils import log_path, tail  # type: ignore[import-not-found, no-redef]

    _log = _get_log()
    _log.info(f"日志文件: {log_path()}")
    for entry in tail(n):
        _log.info(f"  {entry['timestamp']}  {entry['step']}")
        for k, v in entry.items():
            if k not in ("timestamp", "step"):
                _log.info(f"         {k}: {v}")


@app.command()
def reset(
    yes: bool = typer.Option(False, "--yes", help="真正执行删除"),
    force: bool = typer.Option(False, "--force", help="跳过交互式确认"),
    dry_run: bool = typer.Option(False, "--dry-run", help="显式 dry-run"),
) -> None:
    """重置项目运行时目录 (默认 dry-run 预览)."""
    try:
        from ..cli.reset_project import reset_project as _reset
    except ImportError:
        _ensure_path()
        from cli.reset_project import reset_project as _reset  # type: ignore[import-not-found, no-redef]
    _reset(yes=yes, force=force, dry_run=dry_run)


@app.command()
def convert(
    split: str = typer.Option("7:2:1", "--split", help="train:val:test 比例"),
    dry_run: bool = typer.Option(False, "--dry-run", help="只预览, 不写文件"),
    no_copy: bool = typer.Option(False, "--no-copy", help="不复制图片"),
    copy_untagged: bool = typer.Option(False, "--copy-untagged", help="复制无标注图片到 pending_annotation/"),
) -> None:
    """数据集转换: COCO/YOLO → YOLO 格式 + train/val/test 划分."""
    try:
        from ..data_pipeline.convert_utils import convert_dataset
    except ImportError:
        _ensure_path()
        from data_pipeline.convert_utils import convert_dataset  # type: ignore[import-not-found, no-redef]

    parts = split.split(":")
    if len(parts) != 3:
        _log = _get_log()
        _log.error(f"无效比例: {split}, 应为 a:b:c 格式 (如 7:2:1)")
        raise typer.Exit(code=1)
    try:
        s = sum(float(x) for x in parts)
        ratio: Tuple[float, float, float] = (
            float(parts[0]) / s, float(parts[1]) / s, float(parts[2]) / s)
    except (ValueError, ZeroDivisionError):
        _log = _get_log()
        _log.error(f"无效比例: {split}")
        raise typer.Exit(code=1)

    convert_dataset(split_ratio=ratio, copy_images=not no_copy, dry_run=dry_run)
    _scan_untagged(copy_to_pending=copy_untagged, dry_run=dry_run)


@app.command()
def train(
    dataset: str = typer.Option("", "--dataset", "-d", help="数据集名 (如 archive_merged)"),
    yaml_file: Optional[str] = typer.Option(None, "--yaml", help="YAML 配置文件路径"),
    model: str = typer.Option("", "--model", "-m", help="预训练权重路径"),
    epochs: Optional[int] = typer.Option(None, "--epochs", "-e", help="训练轮数"),
    imgsz: Optional[int] = typer.Option(None, "--imgsz", help="图像尺寸"),
    batch: Optional[int] = typer.Option(None, "--batch", "-b", help="批次大小"),
    workers: Optional[int] = typer.Option(None, "--workers", "-w", help="数据加载线程数 (0=单进程)"),
    device: Optional[str] = typer.Option(None, "--device", help="设备 (cpu/0/auto)"),
    config_out: Optional[str] = typer.Option(None, "--gen-config", help="生成 YAML 配置模板并退出"),
) -> None:
    """训练 YOLO 模型 (支持 --yaml 配置文件 + CLI 覆盖)."""
    try:
        from ..training.config import TrainingConfig, from_yaml, merge, to_yaml
        from ..training.trainer import train as _train
    except ImportError:
        _ensure_path()
        from training.config import TrainingConfig, from_yaml, merge, to_yaml  # type: ignore[import-not-found, no-redef]
        from training.trainer import train as _train  # type: ignore[import-not-found, no-redef]

    # --gen-config: 生成 YAML 模板 (已存在则保留用户修改的值)
    if config_out:
        yaml_data: dict = from_yaml(config_out) if _Path(config_out).exists() else {}
        base = {k: v for k, v in yaml_data.items()
                if k in TrainingConfig.model_fields}
        kwargs = dict(base) if base else {"data": dataset or "your_dataset_name"}
        cfg = TrainingConfig.model_validate(kwargs)
        to_yaml(cfg, config_out)
        _log = _get_log()
        _log.info(f"配置模板已生成: {config_out}")
        return

    # YAML 参数
    yaml_kwargs = from_yaml(yaml_file) if yaml_file else None

    # CLI 参数 (非 None 才覆盖 YAML)
    cli_kwargs = {
        "data": dataset or None,
        "model": model or None,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "workers": workers,
        "device": device,
    }

    cfg = merge(yaml_kwargs=yaml_kwargs, cli_kwargs=cli_kwargs)
    _train(cfg)


# ── 注册表子命令组 ──

registry_app = typer.Typer(help="查看已注册的数据格式转换器")
app.add_typer(registry_app, name="registry")


@registry_app.command("list")
def registry_list() -> None:
    """列出所有已注册的数据格式转换器."""
    try:
        from ..data_pipeline.registry import list_converters
    except ImportError:
        _ensure_path()
        from data_pipeline.registry import list_converters  # type: ignore[import-not-found, no-redef]

    _log = _get_log()
    converters = list_converters()
    if not converters:
        _log.info("(无已注册的转换器)")
        return
    _log.info(f"已注册 {len(converters)} 个转换器:")
    for name in converters:
        _log.info(f"  - {name}")


@registry_app.command("info")
def registry_info(name: str = typer.Argument(..., help="转换器名称, 如 coco")) -> None:
    """查看指定转换器的详情."""
    try:
        from ..data_pipeline.registry import get_converter, list_converters
    except ImportError:
        _ensure_path()
        from data_pipeline.registry import get_converter, list_converters  # type: ignore[import-not-found, no-redef]

    _log = _get_log()
    conv = get_converter(name)
    if conv is None:
        all_names = list_converters()
        _log.warning(f"未找到转换器: {name}")
        if all_names:
            _log.info(f"可用: {', '.join(all_names)}")
        raise typer.Exit(code=1)

    c = conv()
    _log.info(f"名称:       {c.name}")
    _log.info(f"类:         {conv.__name__}")
    _log.info(f"模块:       {conv.__module__}")
    _log.info(f"基类:       {[b.__name__ for b in conv.__mro__]}")
    doc = (conv.__doc__ or "").strip().split("\n")[0]
    _log.info(f"说明:       {doc}")


@app.command("data-list")
def data_list() -> None:
    """列出 data/processed/ 下所有可用数据集."""
    try:
        from ..common.paths import PROCESS_DATA_DIR
    except ImportError:
        _ensure_path()
        from common.paths import PROCESS_DATA_DIR  # type: ignore[import-not-found, no-redef]

    _log = _get_log()
    if not PROCESS_DATA_DIR.exists():
        _log.warning("processed 目录不存在, 请先运行 odp convert")
        return

    datasets = sorted(
        d.name for d in PROCESS_DATA_DIR.iterdir()
        if d.is_dir() and (d / "data.yaml").exists()
    )
    if not datasets:
        _log.warning("无数据集, 请先运行 odp convert")
        return
    _log.info(f"已处理 {len(datasets)} 个数据集:")
    for name in datasets:
        _log.info(f"  - {name}")


@app.command()
def quality(
    dataset: str = typer.Option("", "--dataset", "-d", help="指定数据集名 (默认全部)"),
    json_output: bool = typer.Option(False, "--json", help="导出 JSON 报告到 quality_reports/"),
) -> None:
    """数据质量检测: 标注校验 / 配对 / 分布 / bbox 统计."""
    try:
        from ..data_quality import quality_check
    except ImportError:
        _ensure_path()
        from data_quality import quality_check  # type: ignore[import-not-found, no-redef]

    quality_check(dataset_name=dataset or None, json_output=json_output)


@app.command()
def sysinfo() -> None:
    """打印运行时环境快照."""
    try:
        from ..common.system_utils import print_system_info
    except ImportError:
        _ensure_path()
        from common.system_utils import print_system_info  # type: ignore[import-not-found, no-redef]
    print_system_info()


if __name__ == "__main__":
    app()
