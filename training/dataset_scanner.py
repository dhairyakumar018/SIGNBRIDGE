"""
SignBridge AI — Dataset Scanner

Scans data/raw/ directory, discovers classes automatically, validates video files using OpenCV,
checks minimum sample thresholds, detects corrupted files, and generates dataset reports.
"""

import os
import json
import cv2
from pathlib import Path
from typing import Dict, List, Any

from training.utils import setup_logger

logger = setup_logger("dataset_scanner")


class DatasetScanner:
    """Scans and validates sign-language video datasets."""

    def __init__(self, raw_dir: str = "data/raw", config: Dict[str, Any] = None):
        self.raw_dir = Path(raw_dir)
        self.config = config or {}
        self.supported_exts = set(
            self.config.get("supported_extensions", [".mp4", ".avi", ".mov", ".mkv", ".webm"])
        )
        self.min_videos_per_class = self.config.get("min_videos_per_class", 5)


    def scan_dataset(self) -> Dict[str, Any]:
        """
        Scans data/raw/ directory, validates videos, and generates statistics.
        Returns dataset metadata dict.
        """
        if not self.raw_dir.exists():
            self.raw_dir.mkdir(parents=True, exist_ok=True)
            logger.warning(f"Created empty raw dataset directory at {self.raw_dir}")

        class_dirs = [d for d in sorted(self.raw_dir.iterdir()) if d.is_dir()]
        
        classes: List[str] = []
        class_files: Dict[str, List[Path]] = {}
        valid_videos: Dict[str, List[Dict[str, Any]]] = {}
        corrupted_videos: List[Dict[str, Any]] = []

        total_files = 0
        total_valid = 0
        total_duration = 0.0
        fps_list = []
        resolution_list = []

        for cdir in class_dirs:
            class_name = cdir.name
            classes.append(class_name)
            valid_videos[class_name] = []

            files = [
                f for f in cdir.iterdir()
                if f.is_file() and f.suffix.lower() in self.supported_exts
            ]
            class_files[class_name] = files
            total_files += len(files)

            for video_path in files:
                info = self._validate_video(video_path, class_name)
                if info["valid"]:
                    valid_videos[class_name].append(info)
                    total_valid += 1
                    total_duration += info["duration_sec"]
                    if info["fps"] > 0:
                        fps_list.append(info["fps"])
                    resolution_list.append((info["width"], info["height"]))
                else:
                    corrupted_videos.append(info)

        avg_fps = round(sum(fps_list) / len(fps_list), 1) if fps_list else 0.0
        avg_duration = round(total_duration / total_valid, 2) if total_valid > 0 else 0.0

        # Class auto-detection label mapping
        label_map = {name: i for i, name in enumerate(classes)}
        inv_label_map = {i: name for i, name in enumerate(classes)}

        report_data = {
            "language": self.config.get("language", "ISL"),
            "raw_dir": str(self.raw_dir),
            "classes": classes,
            "label_map": label_map,
            "num_classes": len(classes),
            "total_files": total_files,
            "total_valid": total_valid,
            "total_corrupted": len(corrupted_videos),
            "avg_duration_sec": avg_duration,
            "avg_fps": avg_fps,
            "class_counts": {c: len(valid_videos[c]) for c in classes},
            "valid_videos": valid_videos,
            "corrupted_videos": corrupted_videos,
        }

        # Check minimum class sample thresholds & warnings
        self._check_dataset_health(report_data)

        # Save class labels mapping to models/labels.json
        self._save_labels_json(inv_label_map, classes)

        # Generate markdown report in reports/dataset_report.md
        self.generate_dataset_report(report_data)

        return report_data

    def _validate_video(self, video_path: Path, class_name: str) -> Dict[str, Any]:
        """Validates video file integrity using OpenCV."""
        info = {
            "path": str(video_path),
            "filename": video_path.name,
            "class_name": class_name,
            "valid": False,
            "frames": 0,
            "fps": 0.0,
            "duration_sec": 0.0,
            "width": 0,
            "height": 0,
            "error": None,
        }

        try:
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                info["error"] = "Cannot open video file"
                return info

            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()

            if frames <= 0 or width <= 0 or height <= 0:
                info["error"] = "Zero or invalid frame/resolution dimensions"
                return info

            duration = round(frames / fps, 2) if fps > 0 else 0.0

            info["valid"] = True
            info["frames"] = frames
            info["fps"] = round(fps, 1)
            info["duration_sec"] = duration
            info["width"] = width
            info["height"] = height

        except Exception as e:
            info["error"] = str(e)

        return info

    def _check_dataset_health(self, data: Dict[str, Any]):
        """Prints formatted summary and issues health warnings for class imbalance or low samples."""
        print("\n" + "=" * 50)
        print(f"  SIGNBRIDGE DATASET SCAN SUMMARY ({data['language']})")
        print("=" * 50)
        print(f"  Classes Discovered: {data['num_classes']}")
        print(f"  Total Video Files:  {data['total_files']}")
        print(f"  Valid Videos:       {data['total_valid']}")
        print(f"  Corrupted Videos:   {data['total_corrupted']}")
        print(f"  Avg Duration:       {data['avg_duration_sec']} sec")
        print(f"  Avg FPS:            {data['avg_fps']}")
        print("-" * 50)

        for c, count in data["class_counts"].items():
            status = "OK" if count >= self.min_videos_per_class else "LOW SAMPLE WARNING"
            print(f"  {c:<20} {count:>4} videos  [{status}]")
        print("=" * 50 + "\n")

    def _save_labels_json(self, inv_label_map: Dict[int, str], classes: List[str]):
        """Saves label map to models/labels.json."""
        out_dir = Path("models")
        out_dir.mkdir(parents=True, exist_ok=True)
        labels_path = out_dir / "labels.json"

        content = {
            "signs": classes,
            "special_commands": ["SPACE", "DELETE", "CLEAR", "PERIOD", "QUESTION", "CONFIRM"],
            "label_map": {str(k): v for k, v in inv_label_map.items()},
            "num_classes": len(classes),
            "version": "v1-auto",
        }

        with open(labels_path, "w", encoding="utf-8") as f:
            json.dump(content, f, indent=2)

        logger.info(f"Saved auto-detected class labels to {labels_path}")

    def generate_dataset_report(self, data: Dict[str, Any]):
        """Generates markdown report in reports/dataset_report.md."""
        rep_dir = Path("reports")
        rep_dir.mkdir(parents=True, exist_ok=True)
        report_path = rep_dir / "dataset_report.md"

        lines = [
            "# SignBridge AI — Dataset Scan Report",
            "",
            f"- **Language**: `{data['language']}`",
            f"- **Classes Discovered**: `{data['num_classes']}`",
            f"- **Total Video Files**: `{data['total_files']}`",
            f"- **Valid Videos**: `{data['total_valid']}`",
            f"- **Corrupted Videos**: `{data['total_corrupted']}`",
            f"- **Average Duration**: `{data['avg_duration_sec']} sec`",
            f"- **Average FPS**: `{data['avg_fps']}`",
            "",
            "## Class Breakdown",
            "",
            "| Class Name | Valid Videos | Status |",
            "|------------|--------------|--------|",
        ]

        for c, count in data["class_counts"].items():
            status = "✅ Sufficient" if count >= self.min_videos_per_class else "⚠️ Needs more videos"
            lines.append(f"| `{c}` | {count} | {status} |")

        if data["corrupted_videos"]:
            lines.extend([
                "",
                "## Corrupted / Skipped Files",
                "",
                "| File | Error |",
                "|------|-------|",
            ])
            for item in data["corrupted_videos"]:
                lines.append(f"| `{item['filename']}` | {item['error']} |")

        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        logger.info(f"Saved dataset report to {report_path}")
