from __future__ import annotations

import importlib.metadata
import platform

import torch

PACKAGES = ("numpy", "pandas", "scikit-learn", "torch", "mlflow")

print(f"Python: {platform.python_version()}")
for package in PACKAGES:
    try:
        print(f"{package}: {importlib.metadata.version(package)}")
    except importlib.metadata.PackageNotFoundError:
        print(f"{package}: NOT INSTALLED")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA runtime: {torch.version.cuda}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
