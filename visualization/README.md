# Bird Detector JSON 可视化脚本

本目录提供一个离线可视化脚本，用于读取 bird detector 在 output 目录下导出的 JSON 检测结果，并生成一张汇总图。

脚本文件：visualization.py

## 功能概览

脚本会输出一个 2x2 汇总图（默认保存为 summary.png），包含：

1. Detections By Session File：按结果文件统计检测数量
2. Confidence Distribution：置信度分布
3. Detections Per Frame：每帧检测数
4. BBox Center Heatmap：检测框中心热力图

## 输入数据格式

脚本会读取匹配到的 JSON 文件。每个 JSON 文件应是数组，数组元素为检测对象，示例结构如下：

```json
[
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
]
```

字段说明：

- label：类别名（当前项目通常为 bird）
- confidence：置信度，建议范围 0 到 1
- frame_index：帧索引
- bbox：检测框，包含 x/y/width/height

## 环境准备

在本目录执行：

```bash
uv sync
```

这会根据 pyproject.toml 安装 matplotlib 等依赖。

## 快速开始

在本目录执行：

```bash
uv run python visualization.py --output-dir ../output --save ./summary.png
```

运行后会在终端打印保存路径。

## 常用命令

1. 读取 output 下所有 JSON 并生成图：

```bash
uv run python visualization.py --output-dir ../output --mode all --save ./summary.png
```

2. 只读取最新 JSON 文件：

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
| --output-dir | 检测 JSON 所在目录 | ../output |
| --pattern | JSON 匹配模式 | *.json |
| --mode | 读取模式：all 或 latest | all |
| --save | 图片输出路径 | ./summary.png |
| --show | 保存后弹窗展示 | false |

## 常见问题

1. 提示 Missing dependency 'matplotlib'

先执行：

```bash
uv sync
```

2. 提示 No JSON files found

检查 --output-dir 路径是否正确，以及目录内是否有符合 --pattern 的 JSON 文件。

3. 提示 no detection records were loaded

说明找到了 JSON 文件，但内容不符合预期结构，重点检查：

- 顶层是否为数组
- 每个元素是否为对象
- 是否包含 bbox 对象与关键字段
