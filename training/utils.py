"""
SignBridge AI — Pipeline Utilities

Provides hardware detection, config loading, logging, file hashing,
and report generation helpers for the training pipeline.
"""

import os
import sys
import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, Any, Tuple

import yaml
import psutil


def setup_logger(name: str = "pipeline", log_file: str = "logs/pipeline.log") -> logging.Logger:
    """Configures structured file and console logging."""
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)

    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")

        # File Handler
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        # Console Handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger


def load_config(config_path: str = "configs/training.yaml") -> Dict[str, Any]:
    """Loads YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config


def detect_hardware() -> Dict[str, Any]:
    """Detects available CPU, RAM, GPU, and CUDA hardware capabilities."""
    info = {
        "cpu_count": psutil.cpu_count(logical=True),
        "cpu_physical": psutil.cpu_count(logical=False),
        "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "gpu_available": False,
        "cuda_available": False,
        "gpu_name": "None",
    }

    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            info["gpu_available"] = True
            info["cuda_available"] = True
            info["gpu_name"] = gpus[0].name
    except Exception:
        pass

    return info


def print_hardware_summary(info: Dict[str, Any]):
    """Prints hardware summary formatted cleanly."""
    print("=" * 50)
    print("  HARDWARE ACCELERATION STATUS")
    print("=" * 50)
    print(f"  CPU Cores:    {info['cpu_count']} (Physical: {info['cpu_physical']})")
    print(f"  RAM Memory:   {info['ram_gb']} GB")
    if info["cuda_available"]:
        print(f"  GPU Device:   {info['gpu_name']} (CUDA Enabled)")
    else:
        print("  GPU Device:   CUDA Unavailable — Running on CPU")
    print("=" * 50 + "\n")


def compute_file_hash(file_path: str) -> str:
    """Computes SHA256 hash of a file for cache invalidation."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()
