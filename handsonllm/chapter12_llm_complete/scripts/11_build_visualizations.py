from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'; OUT.mkdir(exist_ok=True)
# LoRA trainable parameters vs rank
rows=json.loads((OUT/'peft_parameter_counts.json').read_text())
ranks=[r['rank'] for r in rows]; fractions=[100*r['trainable_fraction'] for r in rows]
plt.figure(figsize=(7,4)); plt.plot(ranks,fractions,marker='o'); plt.xlabel('LoRA rank r'); plt.ylabel('Trainable params (% of full projection)'); plt.title('LoRA parameter efficiency'); plt.grid(True,alpha=.3); plt.tight_layout(); plt.savefig(OUT/'01_lora_parameter_efficiency.png',dpi=160); plt.close()
# Reward and DPO losses
for filename, label, outname in [('reward_model_toy_training.json','Pairwise reward loss','02_reward_model_training.png'),('dpo_toy_training.json','DPO loss','03_dpo_training.png')]:
    d=json.loads((OUT/filename).read_text()); hist=d['history']; steps=[x['step'] for x in hist]; key='pairwise_loss' if 'reward' in filename else 'mean_dpo_loss'; vals=[x[key] for x in hist]
    plt.figure(figsize=(7,4)); plt.plot(steps,vals,marker='o'); plt.xlabel('Optimization step'); plt.ylabel(label); plt.title(label+' (synthetic demonstration)'); plt.grid(True,alpha=.3); plt.tight_layout(); plt.savefig(OUT/outname,dpi=160); plt.close()
# weight storage
q=json.loads((OUT/'quantization_memory_estimates.json').read_text())
plt.figure(figsize=(7,4)); plt.bar([x['format'] for x in q],[x['weight_storage_GB_decimal'] for x in q]); plt.ylabel('Raw weight storage (GB, decimal)'); plt.title('Estimated weight storage for 1.1B parameters'); plt.tight_layout(); plt.savefig(OUT/'04_quantization_memory.png',dpi=160); plt.close()
print('Saved 4 visualizations in outputs/.')
