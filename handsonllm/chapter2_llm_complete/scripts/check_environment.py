from __future__ import annotations
import importlib.util, platform, sys
print('Python:', sys.version.split()[0])
print('Platform:', platform.platform())
for name in ['numpy','pandas','matplotlib','scikit-learn','gensim','transformers','torch','sentence_transformers','tokenizers']:
    mod = {'scikit-learn':'sklearn','sentence_transformers':'sentence_transformers'}.get(name,name)
    print(f'{name:22s}:', 'available' if importlib.util.find_spec(mod) else 'not installed (optional)')
try:
    import torch
    print('CUDA available:', torch.cuda.is_available())
    if torch.cuda.is_available(): print('GPU:', torch.cuda.get_device_name(0))
except Exception: pass
