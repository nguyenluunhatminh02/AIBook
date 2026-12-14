"""Lesson 5.6: Chapter 5 exercises 9, 10, and optional 11."""
from pathlib import Path
import sys, argparse
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.datasets import make_blobs, load_wine, fetch_california_housing
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC, SVR
from sklearn.linear_model import SGDClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score, mean_squared_error, mean_absolute_error
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from svm_utils import output_dir

def exercise9():
    X,y=make_blobs(n_samples=800,centers=[(-2,0),(2,0)],cluster_std=.55,random_state=42)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    models={
      "LinearSVC":make_pipeline(StandardScaler(),LinearSVC(C=1,dual="auto",random_state=42,max_iter=20000)),
      "SVC linear":make_pipeline(StandardScaler(),SVC(kernel="linear",C=1)),
      "SGD hinge":make_pipeline(StandardScaler(),SGDClassifier(loss="hinge",alpha=.001,max_iter=5000,tol=1e-5,random_state=42)),
    }
    rows=[]; preds={}
    for name,model in models.items():
        model.fit(Xtr,ytr); p=model.predict(Xte); preds[name]=p
        rows.append({"model":name,"train_accuracy":accuracy_score(ytr,model.predict(Xtr)),"test_accuracy":accuracy_score(yte,p)})
    names=list(preds)
    agreement=[]
    for i in range(len(names)):
        for j in range(i+1,len(names)):
            agreement.append({"model_a":names[i],"model_b":names[j],"prediction_agreement":np.mean(preds[names[i]]==preds[names[j]])})
    pd.DataFrame(rows).to_csv(output_dir()/"exercise9_linear_classifier_comparison.csv",index=False)
    pd.DataFrame(agreement).to_csv(output_dir()/"exercise9_prediction_agreement.csv",index=False)
    print("Exercise 9\n",pd.DataFrame(rows).to_string(index=False))
    print("Prediction agreement\n",pd.DataFrame(agreement).to_string(index=False))

def exercise10():
    data=load_wine(); Xtr,Xte,ytr,yte=train_test_split(data.data,data.target,test_size=.25,random_state=42,stratify=data.target)
    model=OneVsRestClassifier(make_pipeline(StandardScaler(),LinearSVC(C=1,dual="auto",random_state=42,max_iter=30000)))
    model.fit(Xtr,ytr); pred=model.predict(Xte)
    row={"model":"OneVsRest(Scaled LinearSVC)","train_accuracy":accuracy_score(ytr,model.predict(Xtr)),"test_accuracy":accuracy_score(yte,pred),"n_estimators":len(model.estimators_)}
    pd.DataFrame([row]).to_csv(output_dir()/"exercise10_wine_ova_metrics.csv",index=False)
    print("Exercise 10 Wine\n",pd.DataFrame([row]).to_string(index=False))

def exercise11(max_train_samples=2000, n_iter=8):
    print("Fetching California Housing data (requires internet on first run)...")
    data=fetch_california_housing(as_frame=True)
    X=data.data; y=data.target
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
    n=min(max_train_samples,len(Xtr)); X_small=Xtr.iloc[:n]; y_small=ytr.iloc[:n]
    pipeline=make_pipeline(StandardScaler(),SVR())
    params=[
        {"svr__kernel":["linear"], "svr__C":loguniform(0.1,100), "svr__epsilon":[.05,.1,.2,.5]},
        {"svr__kernel":["rbf"], "svr__C":loguniform(0.1,100), "svr__gamma":loguniform(1e-4,1), "svr__epsilon":[.05,.1,.2,.5]},
    ]
    search=RandomizedSearchCV(pipeline,params,n_iter=n_iter,cv=3,scoring="neg_root_mean_squared_error",random_state=42,n_jobs=-1,verbose=1)
    search.fit(X_small,y_small)
    best=search.best_estimator_
    # This deliberately evaluates on a bounded subset for reasonable runtime; adjust to None for all training rows.
    final_n=min(5000,len(Xtr)); final_model=best.fit(Xtr.iloc[:final_n],ytr.iloc[:final_n])
    pred=final_model.predict(Xte)
    row={"tuning_samples":n,"final_train_samples":final_n,"best_params":str(search.best_params_),
         "cv_rmse":-search.best_score_,"test_rmse":mean_squared_error(yte,pred)**.5,"test_mae":mean_absolute_error(yte,pred)}
    pd.DataFrame([row]).to_csv(output_dir()/"exercise11_california_svr_metrics.csv",index=False)
    print(pd.DataFrame([row]).to_string(index=False))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--california",action="store_true",help="Run Exercise 11 on California Housing (downloads data)")
    parser.add_argument("--max-train-samples",type=int,default=2000)
    parser.add_argument("--n-iter",type=int,default=8)
    args=parser.parse_args()
    exercise9(); exercise10()
    if args.california: exercise11(args.max_train_samples,args.n_iter)

if __name__ == "__main__": main()
