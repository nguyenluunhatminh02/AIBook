from pathlib import Path
import sys, argparse
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib.pyplot as plt
from chapter7_core import quantize_symmetric

def demo():
    rng=np.random.default_rng(42); weights=rng.normal(0,0.7,4096).astype(np.float32)
    rows=[]
    for bits in (8,4):
        q, restored, scale=quantize_symmetric(weights,bits)
        rows.append((bits,float(np.mean(np.abs(weights-restored))),float(np.max(np.abs(weights-restored))),4096*bits/8))
    print('Educational quantization demonstration (NOT the GGUF quantization algorithm)')
    print('bits | MAE | max_abs_error | estimated_weight_bytes')
    for row in rows: print(f'{row[0]:>4} | {row[1]:.6f} | {row[2]:.6f} | {row[3]:.0f}')
    plt.figure(figsize=(9,4)); plt.hist(weights,bins=45,alpha=.45,label='FP32 original');
    for bits in (8,4):
        q,r,_=quantize_symmetric(weights,bits); plt.hist(r,bins=45,alpha=.35,label=f'{bits}-bit restored')
    plt.title('Symmetric quantization: illustrative weights'); plt.xlabel('Weight value'); plt.ylabel('Count'); plt.legend(); plt.tight_layout()
    (ROOT/'outputs').mkdir(exist_ok=True); plt.savefig(ROOT/'outputs/01_quantization_histogram.png',dpi=150); plt.close()

def load_gguf(path, prompt, n_ctx=2048, n_gpu_layers=0):
    try: from llama_cpp import Llama
    except ImportError as exc: raise SystemExit('Install requirements-llm.txt to run GGUF inference.') from exc
    model=Llama(model_path=str(path),n_ctx=n_ctx,n_gpu_layers=n_gpu_layers,verbose=False)
    result=model(prompt,max_tokens=160,temperature=0.2)
    print(result['choices'][0]['text'])

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--gguf',type=Path); ap.add_argument('--prompt',default='Explain why quantization can reduce memory use.'); ap.add_argument('--n-ctx',type=int,default=2048); ap.add_argument('--n-gpu-layers',type=int,default=0)
    a=ap.parse_args(); demo()
    if a.gguf: load_gguf(a.gguf,a.prompt,a.n_ctx,a.n_gpu_layers)
