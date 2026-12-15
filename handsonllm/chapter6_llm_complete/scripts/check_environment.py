import sys, platform
print('Python:',sys.version)
print('Platform:',platform.platform())
for name in ['numpy','matplotlib','pandas','torch','transformers']:
 try:
  mod=__import__(name); print(f'{name}:',getattr(mod,'__version__','installed'))
 except Exception as e: print(f'{name}: not installed ({e.__class__.__name__})')
try:
 import torch
 print('CUDA available:',torch.cuda.is_available())
 if torch.cuda.is_available(): print('GPU:',torch.cuda.get_device_name(0))
except ImportError: pass
