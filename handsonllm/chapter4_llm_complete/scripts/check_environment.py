import importlib.util,sys
mods=["numpy","pandas","sklearn","matplotlib","datasets","transformers","sentence_transformers","openai","torch"]
print("Python:",sys.version)
for name in mods: print(f"{name:22s}","installed" if importlib.util.find_spec(name) else "not installed (optional if relevant)")
try:
 import torch
 print("CUDA available:",torch.cuda.is_available())
 if torch.cuda.is_available(): print("GPU:",torch.cuda.get_device_name(0))
except Exception as exc: print("PyTorch check failed:",exc)
