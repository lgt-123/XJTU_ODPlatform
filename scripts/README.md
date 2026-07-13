# 开发期临时入口脚本

在正式安装前，通过脚本快速调试模块。

## 用法（从项目根）

先激活 conda 环境:

```
conda activate odplat
```

然后运行脚本:

```
python scripts/run_predict.py
```

## 注意

项目安装后（pip install -e apps/platform/），请改用 CLI:

```
odp predict --source <path>
```
