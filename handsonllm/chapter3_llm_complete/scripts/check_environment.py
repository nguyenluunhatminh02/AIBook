#!/usr/bin/env python3
from importlib.util import find_spec
import platform
print("Python:", platform.python_version())
for package in ["torch", "numpy", "matplotlib", "transformers", "accelerate"]:
    print(f"{package:14s}: {'installed' if find_spec(package) else 'not installed'}")
try:
    import torch
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
except ImportError:
    pass
