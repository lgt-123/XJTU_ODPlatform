"""数据流水线 — 接入、预处理、数据集划分、YOLO Dataset 封装。

导入本包时自动触发所有已安装转换器的注册.
"""

from od_platform.data_pipeline.convert_utils import convert_dataset
from od_platform.data_pipeline.registry import (
    BaseConverter,
    get_converter,
    list_converters,
    register_converter,
)

__all__ = [
    "BaseConverter",
    "convert_dataset",
    "get_converter",
    "list_converters",
    "register_converter",
]
