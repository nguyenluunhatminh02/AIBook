from pathlib import Path
import argparse, json, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.feature_selection import SelectFromModel
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error
from scipy.stats import randint
from chapter2_project import *

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True, parents=True)


def lesson_2_1(use_real=False):
    housing = load_housing_data(use_real=use_real)
    train, test = stratified_train_test_split(housing)
    train.to_csv(OUT/"lesson_2_1_train_split.csv", index=False)
    test.to_csv(OUT/"lesson_2_1_test_split.csv", index=False)
    info = {"rows": len(housing), "columns": list(housing.columns), "train_rows": len(train), "test_rows": len(test),
            "dataset_mode": "original_book_dataset" if use_real else "synthetic_offline_teaching_sample"}
    (OUT/"lesson_2_1_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("Dataset:", info)
    return housing, train, test


def lesson_2_2(housing=None, use_real=False):
    housing = housing if housing is not None else load_housing_data(use_real=use_real)
    OUT.mkdir(exist_ok=True, parents=True)
    housing.hist(bins=30, figsize=(13, 9))
    plt.tight_layout(); plt.savefig(OUT/"02_housing_histograms.png", dpi=150); plt.close()
    fig, ax = plt.subplots(figsize=(9, 6))
    sc = ax.scatter(housing.longitude, housing.latitude, s=np.maximum(housing.population/40, 5),
                    c=housing.median_house_value, cmap="viridis", alpha=.55)
    fig.colorbar(sc, ax=ax, label="Median house value")
    ax.set(xlabel="Longitude", ylabel="Latitude", title="California housing: geography, population, and value")
    fig.tight_layout(); fig.savefig(OUT/"02_geographical_scatter.png", dpi=150); plt.close(fig)
    corr = housing.select_dtypes(include=np.number).corr(numeric_only=True)
    corr.to_csv(OUT/"02_correlation_matrix.csv")
    fig, ax = plt.subplots(figsize=(9, 7))
    im=ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=75, ha="right")
    ax.set_yticks(range(len(corr.index)), corr.index)
    fig.colorbar(im, ax=ax, label="Correlation")
    ax.set_title("Numerical feature correlations")
    fig.tight_layout(); fig.savefig(OUT/"02_correlation_heatmap.png", dpi=150); plt.close(fig)
    # Income categories distribution.
    cat = add_income_category(housing)["income_cat"].value_counts(normalize=True).sort_index()
    cat.rename("proportion").to_csv(OUT/"02_income_category_distribution.csv")

    # --- Sampling-bias experiment: random vs stratified split ------------
    with_cat = add_income_category(housing)
    full_share = with_cat["income_cat"].value_counts(normalize=True).sort_index()
    _, rand_test = train_test_split(housing, test_size=0.2, random_state=42)
    rand_share = (
        add_income_category(rand_test)["income_cat"]
        .value_counts(normalize=True).sort_index()
    )
    strat_train, strat_test = stratified_train_test_split(
        housing, test_size=0.2, random_state=42
    )
    strat_share = (
        add_income_category(strat_test)["income_cat"]
        .value_counts(normalize=True).sort_index()
    )
    bias_table = pd.DataFrame({
        "full_proportion": full_share,
        "random_test": rand_share,
        "stratified_test": strat_share,
    })
    bias_table["random_delta_pp"] = (
        (bias_table["random_test"] - bias_table["full_proportion"]).abs() * 100
    ).round(4)
    bias_table["stratified_delta_pp"] = (
        (bias_table["stratified_test"] - bias_table["full_proportion"]).abs() * 100
    ).round(4)
    bias_table.to_csv(OUT / "02_sampling_bias_table.csv")
    print("=== SAMPLING-BIAS TABLE ===")
    print(bias_table.to_string())
    strat_max = float(bias_table["stratified_delta_pp"].max())
    rand_max = float(bias_table["random_delta_pp"].max())
    print(f"stratified max |delta| = {strat_max:.2f}pp  |  "
          f"random max |delta| = {rand_max:.2f}pp")

    # Bar chart: full vs random vs stratified proportions.
    labels = [str(c) for c in bias_table.index]
    x = np.arange(len(labels)); width = 0.27
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(x - width, bias_table["full_proportion"] * 100, width,
           label="Full dataset", color="#4C78A8")
    ax.bar(x, bias_table["random_test"] * 100, width,
           label="Test — random split", color="#E45756")
    ax.bar(x + width, bias_table["stratified_test"] * 100, width,
           label="Test — stratified split", color="#54A24B")
    ax.set_xticks(x, labels); ax.set_xlabel("income_cat")
    ax.set_ylabel("Tỷ lệ (%)")
    ax.set_title("Sampling bias: tỷ lệ income_cat — full vs random vs stratified")
    ax.legend(); fig.tight_layout()
    fig.savefig(OUT / "02_income_cat_sampling_bias.png", dpi=150); plt.close(fig)

    # Debugging task: bỏ stratify → nhóm drift nhiều nhất.
    worst_cat = int(bias_table["random_delta_pp"].idxmax())
    print(f"DEBUG: bỏ stratify → nhóm drift nhiều nhất = cat {worst_cat}, "
          f"delta = {rand_max:.2f}pp")

    print("Saved EDA plots, correlation matrix, and sampling-bias experiment.")
    return corr


def lesson_2_3(train_set=None, use_real=False):
    if train_set is None:
        _, train_set, _ = lesson_2_1(use_real=use_real)
    X_train = train_set.drop(columns=TARGET)
    y_train = train_set[TARGET]
    prep = make_preprocessing_pipeline(n_clusters=8)
    X_prepared = prep.fit_transform(X_train, y_train)
    feature_names = prep.get_feature_names_out()
    pd.DataFrame({"feature_name": feature_names}).to_csv(OUT/"03_prepared_feature_names.csv", index=False)
    pd.DataFrame({"row": np.arange(min(20, X_prepared.shape[0]))}).to_csv(OUT/"03_prepared_sample_rows.csv", index=False)
    summary={"input_shape": list(X_train.shape), "output_shape": list(X_prepared.shape), "n_features_out": int(len(feature_names)), "feature_names": feature_names.tolist()}
    (OUT/"03_preprocessing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Prepared matrix shape:", X_prepared.shape)
    return prep, X_prepared


def lesson_2_4(train_set=None, use_real=False):
    if train_set is None:
        _, train_set, _ = lesson_2_1(use_real=use_real)
    X = train_set.drop(columns=TARGET); y = train_set[TARGET]
    scores = evaluate_regressors(X, y, cv=3)
    scores.to_csv(OUT/"04_model_selection_cv.csv", index=False)
    print(scores.to_string(index=False))
    return scores


def lesson_2_5(train_set=None, use_real=False, quick=True):
    if train_set is None:
        _, train_set, _ = lesson_2_1(use_real=use_real)
    X = train_set.drop(columns=TARGET); y=train_set[TARGET]
    search=tune_random_forest(X,y,quick=quick)
    pd.DataFrame(search.cv_results_).sort_values("rank_test_score").to_csv(OUT/"05_search_results.csv", index=False)
    names=search.best_estimator_.named_steps["preprocessing"].get_feature_names_out()
    imp=search.best_estimator_.named_steps["model"].feature_importances_
    df=pd.DataFrame({"feature":names,"importance":imp}).sort_values("importance",ascending=False)
    df.to_csv(OUT/"05_feature_importance.csv",index=False)
    fig,ax=plt.subplots(figsize=(9,6)); top=df.head(15).sort_values("importance")
    ax.barh(top.feature,top.importance); ax.set_title("Top feature importances"); ax.set_xlabel("Importance")
    fig.tight_layout(); fig.savefig(OUT/"05_feature_importance.png",dpi=150); plt.close(fig)
    summary={"best_params":search.best_params_,"best_cv_rmse":float(-search.best_score_)}
    (OUT/"05_tuning_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(summary)
    return search


def lesson_2_6(train_set=None, test_set=None, search=None, use_real=False):
    if train_set is None or test_set is None:
        _, train_set, test_set = lesson_2_1(use_real=use_real)
    X_train=train_set.drop(columns=TARGET); y_train=train_set[TARGET]
    X_test=test_set.drop(columns=TARGET); y_test=test_set[TARGET]
    if search is None:
        search=lesson_2_5(train_set=train_set, quick=True)
    final_model=search.best_estimator_
    predictions=final_model.predict(X_test)
    final_rmse,ci=confidence_interval_rmse(y_test,predictions)
    result={"test_rmse":final_rmse,"rmse_95pct_ci":list(ci),"n_test":len(y_test),"best_params":search.best_params_}
    (OUT/"06_final_test_metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    pd.DataFrame({"actual":y_test.to_numpy(),"predicted":predictions,"residual":y_test.to_numpy()-predictions}).to_csv(OUT/"06_test_predictions.csv",index=False)
    save_model(final_model,OUT/"06_final_model.joblib")
    import joblib
    reloaded=joblib.load(OUT/"06_final_model.joblib")
    sample_predictions=reloaded.predict(X_test.iloc[:5])
    pd.DataFrame({"predicted_value":sample_predictions}).to_csv(OUT/"06_reload_smoke_test.csv",index=False)
    # Compare training and held-out input profiles as a lightweight monitoring example.
    compare_input_profiles(X_train,X_test).to_csv(OUT/"06_input_drift_diagnostic.csv")
    print(result)
    return final_model,result


def run_all(use_real=False, quick=True):
    housing,train,test=lesson_2_1(use_real)
    lesson_2_2(housing)
    lesson_2_3(train)
    lesson_2_4(train)
    search=lesson_2_5(train,quick=quick)
    lesson_2_6(train,test,search)
    return True


def main():
    parser=argparse.ArgumentParser(description="Chapter 2 complete housing ML project")
    parser.add_argument("--real",action="store_true",help="Download and use the original housing.tgz from the book repository")
    parser.add_argument("--lesson",choices=["all","2.1","2.2","2.3","2.4","2.5","2.6"],default="all")
    parser.add_argument("--full-search",action="store_true",help="Use a broader randomized search (slower)")
    args=parser.parse_args()
    if args.lesson=="all": run_all(args.real,not args.full_search); return
    if args.lesson=="2.1": lesson_2_1(args.real)
    elif args.lesson=="2.2": lesson_2_2(use_real=args.real)
    elif args.lesson=="2.3": lesson_2_3(use_real=args.real)
    elif args.lesson=="2.4": lesson_2_4(use_real=args.real)
    elif args.lesson=="2.5": lesson_2_5(use_real=args.real,quick=not args.full_search)
    elif args.lesson=="2.6": lesson_2_6(use_real=args.real)
if __name__=="__main__": main()
