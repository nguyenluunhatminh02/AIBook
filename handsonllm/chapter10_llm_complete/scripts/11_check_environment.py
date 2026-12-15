import sys,importlib.util
print('Python:',sys.version)
for name in ['numpy','pandas','sklearn','scipy','matplotlib','torch','sentence_transformers','datasets','transformers']:
    print(f'{name}:',bool(importlib.util.find_spec(name)))
try:
 import torch
 print('PyTorch:',torch.__version__,'CUDA available:',torch.cuda.is_available())
 if torch.cuda.is_available(): print('GPU:',torch.cuda.get_device_name(0))
except Exception as e: print('Torch check:',repr(e))
