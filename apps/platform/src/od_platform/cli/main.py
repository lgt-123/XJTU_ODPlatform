"""CLI 命令入口 — Typer 应用定义。

所有子命令通过 Typer 装饰器注册到此 app 实例。
命令函数内部使用延迟导入 (lazy import)，避免启动时加载全量依赖。
"""

import typer

app = typer.Typer(
    name="odp",
    help="ODPlatform CLI — 目标检测平台命令行工具",
    no_args_is_help=True,
)


@app.command()
def version() -> None:
    """打印当前版本号。"""
    try:
        from .. import __version__
    except ImportError:
        import sys as _sys
        from pathlib import Path as _Path
        _pkg = _Path(__file__).resolve().parent.parent  # cli/ -> od_platform/
        if str(_pkg) not in _sys.path:
            _sys.path.insert(0, str(_pkg))
        from common._version import __version__  # noqa: F811
    typer.echo(f"ODPlatform v{__version__}")


@app.command()
def check() -> None:
    """环境自检: 验证 Python / PyTorch / YOLO 是否可用。"""
    import sys

    import torch
    from ultralytics import YOLO

    typer.echo(f"Python    {sys.version.split()[0]}")
    typer.echo(f"PyTorch   {torch.__version__}")
    typer.echo(f"CUDA      {'可用' if torch.cuda.is_available() else '不可用 (CPU 模式)'}")
    typer.echo(f"YOLO      {'已安装' if YOLO is not None else '缺失'}")
    typer.echo("[OK] 环境检查通过")


@app.command()
def init() -> None:
    """初始化项目目录结构 (幂等, 可反复执行)。"""
    try:
        from ..cli.init_project import main as init_main
    except ImportError:
        import sys as _sys
        from pathlib import Path as _Path
        _pkg = _Path(__file__).resolve().parent.parent
        if str(_pkg) not in _sys.path:
            _sys.path.insert(0, str(_pkg))
        from cli.init_project import main as init_main  # noqa: F811
    init_main()


@app.command()
def log_command(
    n: int = typer.Option(10, "--lines", "-n", help="显示最近 N 条日志"),
) -> None:
    """查看最近 N 条开发日志。"""
    try:
        from ..common.logging_utils import log_path, tail
    except ImportError:
        import sys as _sys
        from pathlib import Path as _Path
        _pkg = _Path(__file__).resolve().parent.parent
        if str(_pkg) not in _sys.path:
            _sys.path.insert(0, str(_pkg))
        from common.logging_utils import log_path, tail  # noqa: F811

    typer.echo(f"日志文件: {log_path()}\n")
    for entry in tail(n):
        typer.echo(f"  {entry['timestamp']}  {entry['step']}")
        for k, v in entry.items():
            if k not in ("timestamp", "step"):
                typer.echo(f"         {k}: {v}")
        typer.echo()


if __name__ == "__main__":
    app()
