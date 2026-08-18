"""
SignBridge AI — Inspect Dataset Tool

Quick CLI utility to inspect data/raw dataset statistics.
"""

import sys
from training.dataset_scanner import DatasetScanner
from training.utils import load_config


def main():
    config = load_config()
    scanner = DatasetScanner(raw_dir=config["raw_data_dir"], config=config)
    report = scanner.scan_dataset()

    print("\nDataset Inspection Complete.")
    print(f"Total Valid Videos: {report['total_valid']}")
    print(f"Classes: {report['classes']}")


if __name__ == "__main__":
    main()
