"""Check Python, PyTorch, CUDA, and Transformers availability."""
import importlib.util
import platform
import sys

print("Python:", sys.version.split()[0])
print("Platform:", platform.platform())
for package in ("torch", "transformers", "accelerate", "sklearn", "pandas", "matplotlib"):
    print(f"{package}: {'installed' if importlib.util.find_spec(package) else 'not installed'}")

if importlib.util.find_spec("torch"):
    import torch
    print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("VRAM (GiB):", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
