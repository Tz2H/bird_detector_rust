from __future__ import annotations

import argparse
import importlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def load_pyplot():
    try:
        return importlib.import_module("matplotlib.pyplot")
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing dependency 'matplotlib'. Install it with: uv sync"
        ) from exc


plt = load_pyplot()


@dataclass
class Detection:
    label: str
    confidence: float
    frame_index: int
    center_x: float
    center_y: float
    source_file: str


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Visualize detector JSON files from the output directory."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=script_dir.parent / "output",
        help="Directory containing detection JSON files (default: ../output).",
    )
    parser.add_argument(
        "--pattern",
        default="*.json",
        help="Glob pattern for JSON files (default: *.json).",
    )
    parser.add_argument(
        "--mode",
        choices=["all", "latest"],
        default="all",
        help="Use all JSON files or only the latest one (default: all).",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=script_dir / "summary.png",
        help="Path to save the generated figure (default: ./summary.png).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Open the figure window after saving.",
    )
    return parser.parse_args()


def find_json_files(output_dir: Path, pattern: str, mode: str) -> list[Path]:
    files = sorted(output_dir.glob(pattern))
    if not files:
        return []
    if mode == "latest":
        latest = max(files, key=lambda path: path.stat().st_mtime)
        return [latest]
    return files


def to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def to_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def load_detections(json_files: list[Path]) -> list[Detection]:
    detections: list[Detection] = []

    for json_file in json_files:
        payload = load_json_or_ndjson(json_file)
        for item in payload:
            if not isinstance(item, dict):
                continue

            bbox = item.get("bbox")
            if not isinstance(bbox, dict):
                continue

            x = to_float(bbox.get("x"))
            y = to_float(bbox.get("y"))
            width = to_float(bbox.get("width"))
            height = to_float(bbox.get("height"))

            detections.append(
                Detection(
                    label=str(item.get("label", "unknown")),
                    confidence=to_float(item.get("confidence")),
                    frame_index=to_int(item.get("frame_index")),
                    center_x=x + width / 2.0,
                    center_y=y + height / 2.0,
                    source_file=json_file.name,
                )
            )

    return detections


def load_json_or_ndjson(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        raw = f.read()

    stripped = raw.strip()
    if not stripped:
        return []

    if stripped.startswith("["):
        payload = json.loads(stripped)
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        return []

    rows: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def draw_summary_figure(
    detections: list[Detection], source_files: list[Path], save_path: Path
) -> None:
    source_counts = Counter(d.source_file for d in detections)
    frame_counts = Counter(d.frame_index for d in detections)
    confidences = [d.confidence for d in detections]
    center_x = [d.center_x for d in detections]
    center_y = [d.center_y for d in detections]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        f"Bird Detector Output Summary | files={len(source_files)} | detections={len(detections)}",
        fontsize=14,
    )

    ax = axes[0][0]
    top_sources = source_counts.most_common(10)
    if top_sources:
        names = [name for name, _ in top_sources]
        counts = [count for _, count in top_sources]
        ax.bar(names, counts)
        ax.tick_params(axis="x", labelrotation=30)
    else:
        ax.text(0.5, 0.5, "No source file data", ha="center", va="center")
    ax.set_title("Detections By Session File")
    ax.set_ylabel("Count")

    ax = axes[0][1]
    if confidences:
        ax.hist(confidences, bins=20, range=(0.0, 1.0))
    else:
        ax.text(0.5, 0.5, "No confidence data", ha="center", va="center")
    ax.set_title("Confidence Distribution")
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Count")

    ax = axes[1][0]
    if frame_counts:
        sorted_frames = sorted(frame_counts.items())
        x = [frame for frame, _ in sorted_frames]
        y = [count for _, count in sorted_frames]
        ax.plot(x, y, linewidth=1.3)
    else:
        ax.text(0.5, 0.5, "No frame data", ha="center", va="center")
    ax.set_title("Detections Per Frame")
    ax.set_xlabel("Frame Index")
    ax.set_ylabel("Count")

    ax = axes[1][1]
    if center_x and center_y:
        hb = ax.hexbin(center_x, center_y, gridsize=35, mincnt=1, cmap="viridis")
        fig.colorbar(hb, ax=ax, label="Detections")
    else:
        ax.text(0.5, 0.5, "No bbox center data", ha="center", va="center")
    ax.set_title("BBox Center Heatmap")
    ax.set_xlabel("Center X")
    ax.set_ylabel("Center Y")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    json_files = find_json_files(args.output_dir, args.pattern, args.mode)

    if not json_files:
        print(f"No JSON files found in: {args.output_dir}")
        return 1

    detections = load_detections(json_files)
    if not detections:
        print("JSON files were found, but no detection records were loaded.")
        return 1

    draw_summary_figure(detections, json_files, args.save)
    print(f"Saved visualization to: {args.save.resolve()}")

    if args.show:
        image = plt.imread(args.save)
        plt.figure(figsize=(12, 8))
        plt.imshow(image)
        plt.axis("off")
        plt.title("Saved Visualization")
        plt.show()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
