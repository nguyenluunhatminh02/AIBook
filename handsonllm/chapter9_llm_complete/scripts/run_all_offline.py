#!/usr/bin/env python3
"""Run all CPU-friendly Chapter 9 labs; pretrained model downloads are intentionally excluded."""
from pathlib import Path
import subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
for name in ['01_vit_patch_demo.py','03_clip_contrastive_loss.py']:
    print(f'\n===== {name} =====',flush=True)
    subprocess.run([sys.executable,str(ROOT/'scripts'/name)],cwd=ROOT,check=True)
print('\nOffline Chapter 9 labs completed. Pretrained ViT/CLIP/OpenCLIP/BLIP-2 are separate optional commands.')
