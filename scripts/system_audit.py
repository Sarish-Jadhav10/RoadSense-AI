"""System hardware, software, and disk-space audit for RoadSense AI."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
import sys
from pathlib import Path

KEY_PACKAGES = [
    "torch",
    "torchvision",
    "ultralytics",
    "opencv-python",
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "xgboost",
    "fastapi",
    "uvicorn",
    "mlflow",
    "dvc",
    "evidently",
    "pytest",
    "pymysql",
    "pillow",
    "pyyaml",
]


def get_package_version(package_name: str) -> str:
    """Return installed version string for a distribution or 'not installed'."""
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def format_bytes_gb(num_bytes: int) -> str:
    """Format byte count as gibibytes with two decimal places."""
    return f"{num_bytes / (1024 ** 3):.2f} GB"


def report_disk_space(targets: tuple[str, ...]) -> None:
    """Print total and free space for each requested drive root or mount path."""
    print("\n[Disk Space]")
    for target in targets:
        if os.path.exists(target):
            usage = shutil.disk_usage(target)
            print(
                f"  {target:<14}: free {format_bytes_gb(usage.free)} "
                f"/ total {format_bytes_gb(usage.total)}"
            )
        else:
            print(f"  {target:<14}: not present")


def report_pytorch_and_gpu() -> None:
    """Print PyTorch version, CUDA availability, and GPU details."""
    print("\n[PyTorch & GPU]")
    try:
        import torch

        print(f"  torch version    : {torch.__version__}")
        print(f"  torch CUDA build : {torch.version.cuda}")
        cuda_available = torch.cuda.is_available()
        print(f"  CUDA available   : {cuda_available}")
        if cuda_available:
            device_count = torch.cuda.device_count()
            print(f"  GPU count        : {device_count}")
            for idx in range(device_count):
                props = torch.cuda.get_device_properties(idx)
                vram_gb = props.total_memory / (1024 ** 3)
                print(
                    f"  GPU[{idx}]           : {props.name} "
                    f"({vram_gb:.2f} GB VRAM, CC {props.major}.{props.minor})"
                )
    except ImportError as exc:
        print(f"  PyTorch import failed: {exc}")


def main() -> None:
    """Run and print the Day 1 system baseline audit."""
    print("=== RoadSense AI System Audit ===")
    print(f"OS                : {platform.platform()}")
    print(f"Architecture      : {platform.machine()}")
    print(f"Python version    : {sys.version.split()[0]}")
    print(f"Python executable : {sys.executable}")
    print(f"Working directory : {Path.cwd()}")

    report_pytorch_and_gpu()

    print("\n[Key Libraries]")
    for pkg in KEY_PACKAGES:
        print(f"  {pkg:<16}: {get_package_version(pkg)}")

    if platform.system().lower() == "windows":
        report_disk_space(("C:\\", "D:\\"))
    else:
        report_disk_space(("/", "/content/drive"))


if __name__ == "__main__":
    main()
