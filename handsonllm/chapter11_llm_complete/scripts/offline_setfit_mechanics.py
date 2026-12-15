from pathlib import Path
import pandas as pd, json
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
from common import generate_pair_examples
ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/'data'/'synthetic_movie_reviews.csv')
train,test=train_test_split(df,test_size=.2,random_state=42,stratify=df.label)
shots=train.groupby('label',group_keys=False).head(8)
pos,neg=generate_pair_examples(shots.text.tolist(),shots.label.tolist(),max_pairs_per_type=100)
vec=TfidfVectorizer(ngram_range=(1,2),min_df=1)
Xtr=vec.fit_transform(shots.text); Xte=vec.transform(test.text)
clf=LogisticRegression(max_iter=1000,random_state=42).fit(Xtr,shots.label)
pred=clf.predict(Xte)
result={'examples_per_class':8,'n_labeled_examples':len(shots),'positive_pairs_generated':len(pos),'negative_pairs_generated':len(neg),'accuracy':float(accuracy_score(test.label,pred)),'f1':float(f1_score(test.label,pred)),'note':'Offline few-shot baseline + SetFit pair-generation mechanics; embeddings are not contrastively fine-tuned.'}
(ROOT/'outputs'/'offline_fewshot_metrics.json').write_text(json.dumps(result,indent=2)); print(json.dumps(result,indent=2))
