# Bird Detector 输出可视化脚本

本目录提供离线可视化脚本 `visualization.py`，用于读取 bird detector 在 `output` 目录下导出的检测结果并生成汇总图。

## 功能概览

脚本会输出一个 2x2 汇总图（默认保存为 `summary.png`），包含：

1. Detections By Session File：按结果文件统计检测数量
2. Confidence Distribution：置信度分布
3. Detections Per Frame：每帧检测数
4. BBox Center Heatmap：检测框中心热力图

## 输入数据格式

脚本已兼容两种格式：

1. JSON 数组（同步存储模式）
2. NDJSON（异步存储模式，每行一个 JSON 对象）

检测记录的字段示例：

```json
{
  "label": "bird",
  "confidence": 0.83,
  "frame_index": 128,
  "bbox": {
    "x": 412.0,
    "y": 233.0,
    "width": 96.0,
    "height": 74.0
  }
}
```

## 环境准备

在本目录执行：

```bash
uv sync
```

这会根据 `pyproject.toml` 安装 `matplotlib` 等依赖。

## 快速开始

在本目录执行：

```bash
uv run python visualization.py --output-dir ../output --save ./summary.png
```

运行后会在终端打印保存路径。

## 常用命令

1. 读取 `output` 下所有 JSON 并生成图：

```bash
uv run python visualization.py --output-dir ../output --mode all --save ./summary.png
```

2. 只读取最新文件：

```bash
uv run python visualization.py --output-dir ../output --mode latest --save ./summary.png
```

3. 生成后弹窗展示图像：

```bash
uv run python visualization.py --output-dir ../output --show
```

## 参数说明

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--output-dir` | 检测输出所在目录 | `../output` |
| `--pattern` | 文件匹配模式 | `*.json` |
| `--mode` | 读取模式：`all` 或 `latest` | `all` |
| `--save` | 图片输出路径 | `./summary.png` |
| `--show` | 保存后弹窗展示 | `false` |

## 常见问题

1. 提示 `Missing dependency 'matplotlib'`

先执行：

```bash
uv sync
```

2. 提示 `No JSON files found`

检查 `--output-dir` 路径是否正确，以及目录内是否有符合 `--pattern` 的文件。

3. 提示 `JSON files were found, but no detection records were loaded.`

说明找到文件但没有成功解析到有效记录，重点检查：

- 文件是否为空
- NDJSON 每行是否是合法 JSON 对象
- JSON 数组内元素是否为对象
- 记录是否包含 `bbox` 等关键字段
