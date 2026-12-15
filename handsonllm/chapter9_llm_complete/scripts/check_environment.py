import importlib.util, platform
print('Python:', platform.python_version())
for name in ['numpy','PIL','matplotlib','torch','transformers','open_clip']:
    print(f'{name}:', bool(importlib.util.find_spec(name)))
try:
    import torch
    print('PyTorch:', torch.__version__)
    print('CUDA available:', torch.cuda.is_available())
    if torch.cuda.is_available(): print('GPU:', torch.cuda.get_device_name(0))
except Exception as e: print('Torch check failed:',e)
