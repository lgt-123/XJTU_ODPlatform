# ODPlatform 项目方案

## 一、项目概述

**ODPlatform** 是一个面向教学与企业落地的目标检测平台。基于 YOLO（Ultralytics）框架，构建从数据接入、质量检查、配置治理、模型训练评估、推理可视化到前后端集成的完整工程链路。

### 核心定位

> **模型是可替换的变量，工程链路是稳定的常量。** 平台沉淀的是检测任务共有的工程能力，今天用 YOLO11 落地目标检测，明天换成 YOLO26 或 RT-DETR，工程结构不需要改动。

---

## 二、项目结构总览

```
ODPlatform/
├── .odp-workspace              # 根标记：代码自任意位置向上查找，遇到它即为项目根
├── pyproject.toml              # 仓库根：全仓共享工具配置 (ruff / mypy / pytest)
│
├── apps/                       # "端"归类层，为未来端预留
│   ├── platform/               # 训练 + 推理引擎（当前唯一端）
│   │   ├── pyproject.toml      # 该端依赖 + CLI 命令入口
│   │   ├── src/od_platform/    # 真正被 import 的包
│   │   │   ├── common/         # 公共基础层（日志、异常、类型、工具函数）
│   │   │   ├── data_pipeline/  # 数据流水线（接入、预处理、数据集划分）
│   │   │   ├── data_quality/   # 数据质检（标注校验、分布分析、异常检测）
│   │   │   ├── config/         # 配置治理（超参管理、实验配置、版本追踪）
│   │   │   ├── training/       # 训练与评估（训练编排、指标计算、实验跟踪）
│   │   │   ├── inference/      # 推理引擎（批量推理、流式推理、后处理）
│   │   │   ├── visualization/  # 可视化（检测结果绘制、指标曲线、数据分析图）
│   │   │   ├── features/       # 特征工程（手工特征、统计特征、客流特征）
│   │   │   ├── deepseek/       # DeepSeek 集成（智能分析、自然语言交互）
│   │   │   └── cli/            # 命令行入口（站在依赖最上层）
│   │   ├── tests/              # 该端的测试
│   │   ├── configs/            # 端私有配置（YAML 配置文件）
│   │   └── logging/            # 运行时日志
│   ├── web-backend/            # 占位：Web 后端
│   └── desktop/                # 占位：桌面应用
│
├── data/                       # 共享数据
│   ├── raw/                    # 原始数据（只读，绝不就地修改）
│   └── processed/              # 处理后数据集（含固定 train/val/test 划分）
├── models/                     # 共享权重
│   ├── pretrained/             # 预训练权重（输入）
│   └── trained/                # 训练产出权重（产物）
├── runs/                       # 每次训练运行的完整现场
├── scripts/                    # 开发期入口（D1 落地后退役）
├── tests/                      # 跨端测试（占位）
└── docs/                       # 项目文档
```

---

## 三、模块职责说明

### 3.1 common/ — 公共基础层

只被其他模块向下依赖，本身不依赖任何业务模块。

| 子模块 | 职责 |
|--------|------|
| `logging_setup` | 统一日志格式、级别控制、输出目标切换 |
| `exceptions` | 自定义异常体系（DataError, ConfigError, TrainingError 等） |
| `types` | 共享数据类型定义（BBox, Detection, DatasetSplit 等） |
| `io` | 文件读写、YAML/JSON 解析、路径工具 |
| `constants` | 全局常量（默认类别、阈值、路径约定） |

### 3.2 data_pipeline/ — 数据流水线

对应实训项目一"数据流水线" + 实训项目二"数据清洗"。

| 子模块 | 职责 |
|--------|------|
| `ingest` | 多源数据接入（图片、视频、标注文件） |
| `preprocess` | 数据预处理（缩放、归一化、格式转换） |
| `split` | 固定随机种子的 train/val/test 数据集划分 |
| `dataset` | YOLO 格式 Dataset 封装、data.yaml 生成 |
| `augment` | 数据增强策略配置与执行 |

### 3.3 data_quality/ — 数据质检

| 子模块 | 职责 |
|--------|------|
| `annotation_check` | 标注格式校验、越界框检测、类别合法性检查 |
| `distribution` | 类别分布、框尺寸分布、宽高比分布分析 |
| `integrity` | 图片-标注配对完整性、文件损坏检测 |
| `report` | 质检报告生成 |

### 3.4 config/ — 配置治理

| 子模块 | 职责 |
|--------|------|
| `schema` | 配置 Schema 定义（Pydantic / OmegaConf） |
| `experiment` | 实验配置管理（超参组合、消融实验） |
| `resolver` | 配置继承、覆盖、合并 |
| `freeze` | 将运行时配置冻结存档，确保可复现 |

### 3.5 training/ — 训练与评估

| 子模块 | 职责 |
|--------|------|
| `trainer` | 训练编排器（封装 Ultralytics train API） |
| `evaluator` | 评估器（mAP, Precision, Recall, F1） |
| `callbacks` | 训练回调（早停、模型保存、日志记录） |
| `experiment_tracker` | 实验跟踪（超参记录、指标对比） |

### 3.6 inference/ — 推理引擎

| 子模块 | 职责 |
|--------|------|
| `predictor` | 单图/批量推理 |
| `stream` | 视频流推理 |
| `postprocess` | 后处理（NMS、置信度过滤、类别映射） |
| `export` | 模型导出（ONNX, TensorRT 等） |

### 3.7 visualization/ — 可视化

| 子模块 | 职责 |
|--------|------|
| `detection_viz` | 检测结果绘制（框、类别、置信度叠加） |
| `metrics_plot` | 指标曲线绘制（mAP 曲线、Loss 曲线、混淆矩阵） |
| `data_viz` | 数据分布分析图（类别分布、框尺寸分布） |
| `dashboard` | 综合可视化面板 |

### 3.8 features/ — 特征工程

对应实训项目二"特征工程"和"客流统计"。

| 子模块 | 职责 |
|--------|------|
| `extractor` | 手工特征提取（HOG, 颜色直方图等） |
| `statistical` | 统计特征（客流密度、人流方向、时段分布） |
| `aggregator` | 时序聚合（按小时/天/周统计客流） |
| `pipeline` | 特征工程流水线 |

### 3.9 deepseek/ — DeepSeek 集成

| 子模块 | 职责 |
|--------|------|
| `client` | DeepSeek API 客户端封装 |
| `analyzer` | 检测结果智能分析（场景描述、异常标注） |
| `query` | 自然语言查询接口（"图中是否有违规停车？"） |
| `report_gen` | 智能报告生成 |

### 3.10 cli/ — 命令行入口

| 命令 | 说明 |
|------|------|
| `odp data ingest` | 数据接入 |
| `odp data check` | 数据质检 |
| `odp train` | 启动训练 |
| `odp eval` | 模型评估 |
| `odp predict` | 推理预测 |
| `odp viz` | 可视化生成 |
| `odp config show` | 查看配置 |

---

## 四、关键设计决策

### 决定 1：src/ 布局与真实安装
- `apps/platform/src/od_platform/` 是唯一被 `import` 的包
- 通过 `pip install -e .` 以可编辑模式安装，避免 `sys.path` 污染
- 开发期用 `scripts/` 里的小脚本桥接，正式发布后退役

### 决定 2：.odp-workspace 根标记
- 代码任意深度向上查找该文件，即为项目根
- 避免硬编码路径，支持任意位置运行

### 决定 3：apps/ 分层
- 将不同"端"（platform, web-backend, desktop）平级放置
- 今天只建 platform，web-backend 和 desktop 留占位

### 决定 4：共享 vs 私有
- `data/`, `models/`, `runs/` 跨端共享
- `configs/`, `logging/` 各端私有
- `docs/` 随代码版本控制

### 决定 5：读写分离
- `data/raw/` 只读，绝不就地修改
- `data/processed/` 由 raw 通过流水线生成
- `models/pretrained/`（输入）与 `trained/`（产物）分离

### 决定 6：测试策略
- 各端的测试放 `apps/<端>/tests/`
- 跨端集成测试放根 `tests/`（占位）
- CI 中先跑端内测试，再跑跨端测试

### 决定 7：依赖方向
- `common/` → 被所有模块依赖，自身不依赖任何模块
- 业务子系统 → 平级、单向依赖、无环
- `cli/` → 站在最上层，依赖所有模块，无人依赖它

---

## 五、技术栈

| 层级 | 技术选型 | 说明 |
|------|----------|------|
| 深度学习框架 | PyTorch 2.5+ (CUDA 13.0) | 训练与推理核心 |
| 检测框架 | Ultralytics (YOLO11/26) | 目标检测引擎 |
| 数据处理 | NumPy, Pandas, OpenCV | 数据预处理与增强 |
| 配置管理 | OmegaConf + Pydantic | 结构化配置 |
| CLI 框架 | Typer + Rich | 命令行界面 |
| 可视化 | Matplotlib, Seaborn | 指标与数据可视化 |
| LLM 集成 | DeepSeek API | 智能分析与报告 |
| 测试 | Pytest | 单元测试与集成测试 |
| 代码质量 | Ruff, MyPy | Lint 与类型检查 |
| 环境管理 | Conda (odplat) | Python 3.12 虚拟环境 |

---

## 六、实训项目对照

### 实训项目一（主链路）

| 需求模块 | 对应代码模块 | 产出物 |
|----------|-------------|--------|
| 数据流水线 | `data_pipeline/` | 数据接入脚本、预处理 Pipeline |
| 数据质检 | `data_quality/` | 质检报告、异常检测工具 |
| 配置治理 | `config/` | 超参配置模板、实验管理 |
| 训练与评估 | `training/` | 训练脚本、mAP 指标报告 |
| 推理与可视化 | `inference/` + `visualization/` | 推理 Demo、检测结果图 |
| 前后端与 DeepSeek 集成 | `deepseek/` + (web-backend) | 智能分析接口 |

### 实训项目二（客流统计）

| 需求模块 | 对应代码模块 | 产出物 |
|----------|-------------|--------|
| 数据清洗 | `data_pipeline/preprocess` | 客流数据清洗脚本 |
| 客流统计 | `features/statistical` | 客流统计算法 |
| 特征工程 | `features/` | 特征提取 Pipeline |
| 模型训练与评估 | `training/` | 客流检测模型 |
| 可视化 | `visualization/` | 客流趋势图、热力图 |

---

## 七、开发阶段规划

| 阶段 | 内容 | 预计产出 |
|------|------|----------|
| **D0** | 设计指南：从 `model.predict()` 推导平台架构 | 设计文档 |
| **D1** | 项目初始化：搭建目录结构、配置 pyproject.toml、跑通冒烟测试 | 可安装的空包 + CLI 骨架 |
| **D2** | 数据流水线：实现数据接入、预处理、数据集划分 | `data_pipeline/` 完成 |
| **D3** | 数据质检 + 配置治理：标注校验、超参管理 | `data_quality/` + `config/` 完成 |
| **D4** | 训练与评估：训练编排、指标计算、实验跟踪 | `training/` 完成 |
| **D5** | 推理与可视化：批量推理、结果绘制、指标图 | `inference/` + `visualization/` 完成 |
| **D6** | DeepSeek 集成 + 特征工程：智能分析、客流统计 | `deepseek/` + `features/` 完成 |
| **D7** | 联调与演示：全链路打通、准备答辩材料 | 完整可演示系统 |

---

## 八、评分标准对照

| 评分项 | 分值 | 对应交付 |
|--------|------|----------|
| 设计文档 | 5 | 本方案文档 + 模块设计 |
| 源代码 | 10 | `od_platform/` 全部模块实现 |
| 项目总结 | 5 | 项目背景、功能、技术、分工说明 |
| 项目模块 | 40 | 完整系统功能与全部流程 |
| 加分项 | 10 | 技术难题攻克、额外功能 |
| 答辩 PPT | 5 | 含名称、成员分工、模块介绍 |
| 运行录屏 | 5 | 有声音讲解 |
| 演示流畅度 | 15 | 流程完整、表达流畅 |
| 提问回答 | 5 | 准确回答问题 |
