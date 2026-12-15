from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from common import softmax, top_k_filter, top_p_filter

TOKENS=["car","truck","bus","bicycle","elephant","train","motorcycle","airplane"]
LOGITS=np.array([4.2,3.4,2.6,1.8,0.3,1.2,1.5,0.8],dtype=float)

def run(output_dir: Path):
    output_dir.mkdir(parents=True,exist_ok=True)
    temps=[0.35,0.7,1.0,1.5,2.0]
    fig,ax=plt.subplots(figsize=(10,5))
    for t in temps:
        ax.plot(TOKENS,softmax(LOGITS,t),marker='o',label=f"T={t}")
    ax.set_title("Temperature changes the next-token distribution")
    ax.set_ylabel("Probability"); ax.tick_params(axis='x',rotation=25); ax.legend()
    fig.tight_layout(); fig.savefig(output_dir/'01_temperature_distributions.png',dpi=150); plt.close(fig)
    base=softmax(LOGITS,1.0)
    variants={"base":base,"top_k_3":top_k_filter(base,3),"top_p_0.80":top_p_filter(base,.80)}
    print("Token probabilities (T=1)")
    for name,p in variants.items():
        print(f"\n{name}")
        for token,prob in sorted(zip(TOKENS,p),key=lambda x:-x[1]):
            if prob>0: print(f"  {token:12s} {prob:.4f}")
    fig,axes=plt.subplots(1,3,figsize=(14,4),sharey=True)
    for ax,(name,p) in zip(axes,variants.items()):
        ax.bar(TOKENS,p); ax.set_title(name); ax.tick_params(axis='x',rotation=70)
    axes[0].set_ylabel("Probability"); fig.tight_layout()
    fig.savefig(output_dir/'02_topk_topp_comparison.png',dpi=150); plt.close(fig)
    return variants
if __name__=='__main__': run(Path(__file__).resolve().parents[1]/'outputs')
