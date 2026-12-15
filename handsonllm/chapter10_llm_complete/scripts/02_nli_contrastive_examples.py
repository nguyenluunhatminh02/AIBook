from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/'data/nli_pairs.csv')
print(df.groupby(['label','pair_type']).size().to_string())
print('\nMNLI label mapping used in the book: 0=entailment, 1=neutral, 2=contradiction')
for label,name in [(0,'ENTAILMENT / positive'),(1,'NEUTRAL'),(2,'CONTRADICTION / negative')]:
    row=df[df.label.eq(label)].iloc[0]
    print(f'\n{name}\nPremise: {row.premise}\nHypothesis: {row.hypothesis}')
