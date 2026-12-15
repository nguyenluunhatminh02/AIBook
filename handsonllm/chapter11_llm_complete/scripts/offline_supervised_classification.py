from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import json
ROOT=Path(__file__).resolve().parents[1]
df=pd.read_csv(ROOT/'data'/'synthetic_movie_reviews.csv')
X_train,X_test,y_train,y_test=train_test_split(df.text,df.label,test_size=.2,random_state=42,stratify=df.label)
vec=TfidfVectorizer(ngram_range=(1,2), min_df=2)
Xt=vec.fit_transform(X_train); Xv=vec.transform(X_test)
model=LogisticRegression(max_iter=1000,random_state=42).fit(Xt,y_train)
pred=model.predict(Xv)
metrics={'accuracy':float(accuracy_score(y_test,pred)),'f1':float(f1_score(y_test,pred)),'n_train':len(X_train),'n_test':len(X_test),'note':'TF-IDF baseline on synthetic data; not BERT fine-tuning.'}
(ROOT/'outputs').mkdir(exist_ok=True)
(ROOT/'outputs'/'offline_supervised_metrics.json').write_text(json.dumps(metrics,indent=2))
print(json.dumps(metrics,indent=2)); print(classification_report(y_test,pred,target_names=['negative','positive']))
