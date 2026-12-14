"""Chapter 2 exercises (1-6) based on the book's California Housing project.
Use --real to download the original dataset. The default is the included offline sample.
"""
from pathlib import Path
import argparse, json, sys
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from scipy.stats import randint, loguniform
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from chapter2_project import *

OUT=ROOT/"outputs"/"exercises"; OUT.mkdir(parents=True,exist_ok=True)

def exercise_1_svr(X_train,y_train, n_iter=6):
    """SVR search on <=5,000 training rows with 3-fold CV as suggested by the book."""
    X=X_train.iloc[:5000]; y=y_train.iloc[:5000]
    pipe=make_model_pipeline(SVR(),n_clusters=6)
    params={"model__kernel":["linear","rbf"],"model__C":loguniform(0.1,100),"model__gamma":loguniform(0.01,1)}
    search=RandomizedSearchCV(pipe,params,n_iter=n_iter,cv=3,scoring="neg_root_mean_squared_error",random_state=42,n_jobs=1)
    search.fit(X,y)
    result={"best_params":search.best_params_,"best_cv_rmse":float(-search.best_score_),"n_rows_used":len(X)}
    (OUT/"exercise_1_svr.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return search,result

def exercise_2_randomized_search(X_train,y_train,n_iter=8):
    pipe=make_model_pipeline(RandomForestRegressor(random_state=42,n_jobs=1),n_clusters=6)
    params={"preprocessing__geo__n_clusters":randint(5,13),"model__n_estimators":randint(40,150),"model__max_features":randint(4,10)}
    search=RandomizedSearchCV(pipe,params,n_iter=n_iter,cv=3,scoring="neg_root_mean_squared_error",random_state=42,n_jobs=1)
    search.fit(X_train,y_train)
    result={"best_params":search.best_params_,"best_cv_rmse":float(-search.best_score_)}
    (OUT/"exercise_2_randomized_search.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return search,result

def exercise_3_select_from_model(X_train,y_train):
    base_prep=make_preprocessing_pipeline(n_clusters=6)
    selector=SelectFromModel(RandomForestRegressor(n_estimators=50,random_state=42,n_jobs=1),threshold="median")
    pipeline=Pipeline([("preprocessing",base_prep),("selection",selector),
                       ("model",RandomForestRegressor(n_estimators=70,random_state=42,n_jobs=1))])
    pipeline.fit(X_train,y_train)
    selected=int(pipeline.named_steps["selection"].get_support().sum())
    result={"transformed_features":int(base_prep.fit_transform(X_train,y_train).shape[1]),"selected_features":selected}
    (OUT/"exercise_3_feature_selection.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return pipeline,result

def exercise_4_knn_price_feature(X_train,y_train):
    """Append a KNN estimate based on geographic coordinates as an engineered feature."""
    base_prep=make_preprocessing_pipeline(n_clusters=6)
    knn_adder=KNNPriceFeatureAdder(n_neighbors=10,weights="distance")
    # Both branches receive y during fit_transform; the second branch learns local prices.
    combined=ColumnTransformer([
        ("base",base_prep,list(X_train.columns)),
        ("knn_local_price",knn_adder,["latitude","longitude"]),
    ],remainder="drop")
    pipeline=Pipeline([("features",combined),("model",RandomForestRegressor(n_estimators=70,random_state=42,n_jobs=1))])
    pipeline.fit(X_train,y_train)
    n_features=pipeline.named_steps["features"].transform(X_train.iloc[:10]).shape[1]
    result={"combined_feature_count":int(n_features),"knn_feature_appended":True}
    (OUT/"exercise_4_knn_price_feature.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return pipeline,result

def exercise_5_gridsearch_preparation(X_train,y_train):
    pipe=make_model_pipeline(RandomForestRegressor(random_state=42,n_jobs=1),n_clusters=6)
    params={"preprocessing__geo__n_clusters":[5,8,10],"model__n_estimators":[40,70],"model__max_features":[5,8]}
    search=GridSearchCV(pipe,params,cv=3,scoring="neg_root_mean_squared_error",n_jobs=1)
    search.fit(X_train,y_train)
    result={"best_params":search.best_params_,"best_cv_rmse":float(-search.best_score_)}
    (OUT/"exercise_5_preparation_gridsearch.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return search,result

def exercise_6_scaler_clone():
    rng=np.random.default_rng(42)
    X=pd.DataFrame({"feature_a":rng.normal(3,4,120),"feature_b":rng.normal(-2,0.5,120),"constant":np.ones(120)})
    scaler=StandardScalerClone().fit(X)
    transformed=scaler.transform(X)
    restored=scaler.inverse_transform(transformed)
    max_abs=float(np.max(np.abs(restored-X.to_numpy())))
    names=scaler.get_feature_names_out().tolist()
    result={"max_absolute_inverse_error":max_abs,"feature_names":names,"round_trip_passed":bool(max_abs<1e-10)}
    (OUT/"exercise_6_scaler_clone.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return scaler,result

def main():
    p=argparse.ArgumentParser(); p.add_argument("--real",action="store_true"); p.add_argument("--exercise",choices=["all","1","2","3","4","5","6"],default="all"); p.add_argument("--include-svr",action="store_true")
    a=p.parse_args()
    data=load_housing_data(use_real=a.real); train,_=stratified_train_test_split(data); X=train.drop(columns=TARGET); y=train[TARGET]
    exercises={"1":lambda:exercise_1_svr(X,y),"2":lambda:exercise_2_randomized_search(X,y),"3":lambda:exercise_3_select_from_model(X,y),"4":lambda:exercise_4_knn_price_feature(X,y),"5":lambda:exercise_5_gridsearch_preparation(X,y),"6":exercise_6_scaler_clone}
    selected=list(exercises) if a.exercise=="all" else [a.exercise]
    for key in selected:
        if key=="1" and not a.include_svr:
            print("Skipping Exercise 1 SVR: pass --include-svr to run this slower search."); continue
        print("Running exercise",key); exercises[key]()
if __name__=="__main__": main()
