from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'outputs/toy_embedding_metrics.json'
if not p.exists():
    print('Run 04_train_toy_biencoder.py first.')
else:
    print(p.read_text())
print('\nFor real embedding evaluation, use STS-B (Pearson/Spearman) and broader MTEB tasks; a single STS score is not enough.')
