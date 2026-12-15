import importlib.util, platform
print('Python:',platform.python_version())
for pkg in ['torch','sklearn','transformers','datasets','evaluate','seqeval','setfit']:
 print(f'{pkg}:', bool(importlib.util.find_spec(pkg)))
try:
 import torch
 print('PyTorch:',torch.__version__,'CUDA available:',torch.cuda.is_available())
 if torch.cuda.is_available(): print('GPU:',torch.cuda.get_device_name(0))
except Exception as e: print('PyTorch check failed:',e)
