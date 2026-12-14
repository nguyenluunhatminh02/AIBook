"""Reusable code for Chapter 2: End-to-End Machine Learning Project.

The default dataset is a deterministic offline teaching sample with the same
column schema as the book's modified California Housing dataset. Set
use_real=True (or pass --real to the runner) to download the book dataset from
https://github.com/ageron/data/raw/main/housing.tgz.
"""
from __future__ import annotations
from pathlib import Path
import tarfile
import urllib.request
import warnings
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor, NearestNeighbors
from sklearn.feature_selection import SelectFromModel
from sklearn.utils.validation import check_array, check_is_fitted

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"
OUTPUT_DIR = ROOT / "outputs"
TARGET = "median_house_value"
NUMERIC_FEATURES = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income"
]
CATEGORICAL_FEATURES = ["ocean_proximity"]


def make_synthetic_housing(n_samples: int = 2_000, random_state: int = 42) -> pd.DataFrame:
    """Create deterministic offline data with the Chapter 2 housing schema.

    This is a teaching fallback, not the original California census dataset.
    """
    rng = np.random.default_rng(random_state)
    longitude = rng.uniform(-124.2, -114.3, n_samples)
    latitude = rng.uniform(32.5, 42.0, n_samples)
    median_income = np.clip(rng.lognormal(mean=1.18, sigma=0.55, size=n_samples), 0.5, 15.0)
    housing_median_age = rng.integers(1, 53, n_samples).astype(float)
    households = np.clip(rng.lognormal(mean=5.0, sigma=0.55, size=n_samples), 20, 5000)
    rooms_per_house = np.clip(rng.normal(5.1, 1.0, n_samples), 2.0, 10.0)
    total_rooms = np.clip(households * rooms_per_house, 100, 25000)
    bedrooms_ratio = np.clip(rng.normal(0.22, 0.045, n_samples), 0.08, 0.48)
    total_bedrooms = total_rooms * bedrooms_ratio
    people_per_house = np.clip(rng.normal(2.9, 0.8, n_samples), 0.8, 7.0)
    population = households * people_per_house

    coastal = np.abs(longitude + 122.0) + 0.45 * np.abs(latitude - 37.5) < 2.7
    inland = longitude > -120.0
    categories = np.where(coastal, rng.choice(["NEAR BAY", "NEAR OCEAN"], n_samples),
                 np.where(inland, "INLAND", rng.choice(["<1H OCEAN", "ISLAND"], n_samples, p=[0.96, 0.04])))
    # Create a nonlinear but learnable target with noise and the historical cap used in the source data.
    geo_bonus = 38_000 * coastal + 13_000 * (latitude > 36) - 10_000 * (categories == "INLAND")
    value = (32_000 + 48_000 * median_income + 1_700 * rooms_per_house
             - 950 * people_per_house + geo_bonus
             + 250 * (housing_median_age - 25)
             + rng.normal(0, 42_000, n_samples))
    median_house_value = np.clip(value, 15_000, 500_001)
    frame = pd.DataFrame({
        "longitude": longitude, "latitude": latitude,
        "housing_median_age": housing_median_age,
        "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms,
        "population": population,
        "households": households,
        "median_income": median_income,
        "median_house_value": median_house_value,
        "ocean_proximity": categories,
    })
    # Mimic the missing bedroom counts in the original dataset.
    missing = rng.choice(n_samples, size=max(1, int(0.015 * n_samples)), replace=False)
    frame.loc[missing, "total_bedrooms"] = np.nan
    return frame


def load_housing_data(use_real: bool = False, synthetic_samples: int = 2_000) -> pd.DataFrame:
    """Load original book data when requested; otherwise use deterministic offline sample."""
    if not use_real:
        local_csv = DATA_DIR / "housing_synthetic.csv"
        if local_csv.exists():
            return pd.read_csv(local_csv)
        return make_synthetic_housing(synthetic_samples)
    csv_path = DATA_DIR / "housing" / "housing.csv"
    tar_path = DATA_DIR / "housing.tgz"
    if not csv_path.exists():
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz"
        urllib.request.urlretrieve(url, tar_path)
        # Guard extraction against path traversal.
        with tarfile.open(tar_path, "r:gz") as tar:
            base = DATA_DIR.resolve()
            for member in tar.getmembers():
                target = (DATA_DIR / member.name).resolve()
                if base not in target.parents and target != base:
                    raise ValueError(f"Unsafe archive member path: {member.name}")
            tar.extractall(DATA_DIR)
    return pd.read_csv(csv_path)


def add_income_category(housing: pd.DataFrame) -> pd.DataFrame:
    result = housing.copy()
    result["income_cat"] = pd.cut(
        result["median_income"], bins=[0., 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5]
    )
    if result["income_cat"].isna().any():
        raise ValueError("median_income contains values outside the expected positive range")
    return result


def stratified_train_test_split(housing: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Split using the book's median-income categories, then drop helper column."""
    with_cat = add_income_category(housing)
    train, test = train_test_split(
        with_cat, test_size=test_size, stratify=with_cat["income_cat"], random_state=random_state
    )
    return train.drop(columns="income_cat"), test.drop(columns="income_cat")


class RatioFeatureAdder(BaseEstimator, TransformerMixin):
    """Compute a single ratio from two input columns."""
    def __init__(self, feature_name: str = "ratio"):
        self.feature_name = feature_name
    def fit(self, X, y=None):
        X_arr = check_array(X, ensure_2d=True, dtype=float)
        if X_arr.shape[1] != 2:
            raise ValueError("RatioFeatureAdder expects exactly two input columns")
        self.n_features_in_ = X_arr.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self
    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        X_arr = check_array(X, ensure_2d=True, dtype=float)
        denom = np.where(np.abs(X_arr[:, [1]]) < 1e-12, np.nan, X_arr[:, [1]])
        return X_arr[:, [0]] / denom
    def get_feature_names_out(self, input_features=None):
        return np.asarray([self.feature_name], dtype=object)


class ClusterSimilarity(BaseEstimator, TransformerMixin):
    """Turn latitude/longitude into RBF similarities to learned KMeans centers."""
    def __init__(self, n_clusters: int = 10, gamma: float = 1.0, random_state: int = 42):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state
    def fit(self, X, y=None):
        X_arr = check_array(X, ensure_2d=True, dtype=float)
        if X_arr.shape[1] != 2:
            raise ValueError("ClusterSimilarity expects latitude and longitude")
        self.kmeans_ = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.random_state)
        self.kmeans_.fit(X_arr, sample_weight=y if y is not None and np.ndim(y) == 1 and len(y) == len(X_arr) else None)
        self.n_features_in_ = 2
        return self
    def transform(self, X):
        check_is_fitted(self, "kmeans_")
        X_arr = check_array(X, ensure_2d=True, dtype=float)
        return rbf_kernel(X_arr, self.kmeans_.cluster_centers_, gamma=self.gamma)
    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"Cluster {i} similarity" for i in range(self.n_clusters)], dtype=object)


class KNNPriceFeatureAdder(BaseEstimator, TransformerMixin):
    """Fit a KNN regressor on coordinates and emit a predicted local house value."""
    def __init__(self, n_neighbors: int = 10, weights: str = "distance"):
        self.n_neighbors = n_neighbors
        self.weights = weights
    def fit(self, X, y):
        X_arr = check_array(X, ensure_2d=True, dtype=float)
        if y is None:
            raise ValueError("KNNPriceFeatureAdder requires target values y in fit()")
        self.X_fit_ = X_arr.copy()
        self.y_fit_ = np.asarray(y).ravel().copy()
        self.regressor_ = KNeighborsRegressor(n_neighbors=self.n_neighbors, weights=self.weights)
        self.regressor_.fit(X_arr, self.y_fit_)
        self.n_features_in_ = X_arr.shape[1]
        self.neighbors_ = NearestNeighbors(n_neighbors=min(self.n_neighbors + 1, len(X_arr))).fit(X_arr)
        return self
    def fit_transform(self, X, y=None, **fit_params):
        """Return leave-one-out KNN estimates on the training rows to prevent target leakage."""
        self.fit(X, y)
        X_arr = check_array(X, ensure_2d=True, dtype=float)
        distances, indices = self.neighbors_.kneighbors(X_arr)
        output = np.empty(len(X_arr), dtype=float)
        for row_idx, (row_dist, row_indices) in enumerate(zip(distances, indices)):
            keep = row_indices != row_idx
            row_dist = row_dist[keep][:self.n_neighbors]
            row_indices = row_indices[keep][:self.n_neighbors]
            if len(row_indices) == 0:
                output[row_idx] = float(np.mean(self.y_fit_))
            elif self.weights == "uniform":
                output[row_idx] = float(np.mean(self.y_fit_[row_indices]))
            else:
                zero = row_dist <= 1e-12
                if np.any(zero):
                    output[row_idx] = float(np.mean(self.y_fit_[row_indices[zero]]))
                else:
                    w = 1.0 / row_dist
                    output[row_idx] = float(np.average(self.y_fit_[row_indices], weights=w))
        return output.reshape(-1, 1)
    def transform(self, X):
        check_is_fitted(self, "regressor_")
        X_arr = check_array(X, ensure_2d=True, dtype=float)
        return self.regressor_.predict(X_arr).reshape(-1, 1)
    def get_feature_names_out(self, input_features=None):
        return np.asarray(["knn_local_median_price"], dtype=object)


class StandardScalerClone(BaseEstimator, TransformerMixin):
    """Educational StandardScaler reimplementation with inverse transform and names."""
    def fit(self, X, y=None):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X_arr = check_array(X, ensure_2d=True, dtype=float)
        self.n_features_in_ = X_arr.shape[1]
        self.mean_ = X_arr.mean(axis=0)
        self.scale_ = X_arr.std(axis=0, ddof=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self
    def transform(self, X):
        check_is_fitted(self, ["mean_", "scale_"])
        X_arr = check_array(X, ensure_2d=True, dtype=float)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError("Number of input features differs from fit data")
        return (X_arr - self.mean_) / self.scale_
    def inverse_transform(self, X):
        check_is_fitted(self, ["mean_", "scale_"])
        X_arr = check_array(X, ensure_2d=True, dtype=float)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError("Number of input features differs from fit data")
        return X_arr * self.scale_ + self.mean_
    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "n_features_in_")
        if input_features is None:
            if hasattr(self, "feature_names_in_"):
                return self.feature_names_in_.copy()
            return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        names = np.asarray(input_features, dtype=object)
        if len(names) != self.n_features_in_:
            raise ValueError("input_features length must match n_features_in_")
        if hasattr(self, "feature_names_in_") and not np.array_equal(names, self.feature_names_in_):
            raise ValueError("input_features must match feature_names_in_")
        return names


def make_preprocessing_pipeline(n_clusters: int = 8, gamma: float = 1.0, include_geo_clusters: bool = True):
    """Build a Chapter 2-style ColumnTransformer with ratios, logs, geo, and categories."""
    ratio = lambda name: make_pipeline(
        SimpleImputer(strategy="median"), RatioFeatureAdder(feature_name=name), StandardScaler()
    )
    log_pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(np.log, feature_names_out="one-to-one"),
        StandardScaler()
    )
    cat_pipeline = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore")
    )
    default_num_pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    transformers = [
        ("bedrooms_ratio", ratio("bedrooms_ratio"), ["total_bedrooms", "total_rooms"]),
        ("rooms_per_house", ratio("rooms_per_house"), ["total_rooms", "households"]),
        ("people_per_house", ratio("people_per_house"), ["population", "households"]),
        ("log", log_pipeline, ["total_bedrooms", "total_rooms", "population", "households", "median_income"]),
    ]
    if include_geo_clusters:
        transformers.append(("geo", ClusterSimilarity(n_clusters=n_clusters, gamma=gamma), ["latitude", "longitude"]))
    transformers.append(("cat", cat_pipeline, CATEGORICAL_FEATURES))
    return ColumnTransformer(transformers, remainder=default_num_pipeline, verbose_feature_names_out=True)


def make_model_pipeline(model=None, n_clusters: int = 8):
    if model is None:
        model = RandomForestRegressor(n_estimators=80, random_state=42, n_jobs=1)
    return Pipeline([
        ("preprocessing", make_preprocessing_pipeline(n_clusters=n_clusters)),
        ("model", model),
    ])


def rmse(y_true, y_pred) -> float:
    err = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.sqrt(np.mean(np.square(err))))


def evaluate_regressors(X_train: pd.DataFrame, y_train: pd.Series, cv: int = 3, random_state: int = 42):
    models = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(random_state=random_state),
        "RandomForest": RandomForestRegressor(n_estimators=70, random_state=random_state, n_jobs=1),
    }
    rows = []
    for name, model in models.items():
        pipeline = make_model_pipeline(model=model, n_clusters=6)
        scores = cross_val_score(pipeline, X_train, y_train, scoring="neg_root_mean_squared_error", cv=cv, n_jobs=1)
        rows.append({"model": name, "rmse_mean": float(-scores.mean()), "rmse_std": float(scores.std()), "cv_folds": cv})
    return pd.DataFrame(rows).sort_values("rmse_mean").reset_index(drop=True)


def tune_random_forest(X_train: pd.DataFrame, y_train: pd.Series, quick: bool = True):
    pipeline = make_model_pipeline(
        RandomForestRegressor(random_state=42, n_jobs=1), n_clusters=6
    )
    if quick:
        param_grid = {
            "preprocessing__geo__n_clusters": [5, 8],
            "model__n_estimators": [35, 55],
            "model__max_features": [8],
        }
        search = GridSearchCV(pipeline, param_grid, cv=3, scoring="neg_root_mean_squared_error", n_jobs=1, return_train_score=True)
    else:
        from scipy.stats import randint
        param_dist = {
            "preprocessing__geo__n_clusters": randint(5, 13),
            "model__n_estimators": randint(50, 180),
            "model__max_features": randint(4, 10),
        }
        search = RandomizedSearchCV(pipeline, param_dist, n_iter=12, cv=3,
                                    scoring="neg_root_mean_squared_error", random_state=42,
                                    n_jobs=1, return_train_score=True)
    search.fit(X_train, y_train)
    return search


def confidence_interval_rmse(y_true, y_pred, confidence: float = 0.95):
    squared_errors = np.square(np.asarray(y_pred) - np.asarray(y_true))
    df = len(squared_errors) - 1
    interval = t.interval(confidence, df=df, loc=squared_errors.mean(), scale=squared_errors.std(ddof=1) / np.sqrt(len(squared_errors)))
    return rmse(y_true, y_pred), tuple(float(np.sqrt(max(v, 0))) for v in interval)


def save_model(model, path: Path | str):
    import joblib
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def profile_numeric_inputs(frame: pd.DataFrame):
    numeric = frame.select_dtypes(include=np.number)
    return pd.DataFrame({"mean": numeric.mean(), "std": numeric.std(), "missing_rate": numeric.isna().mean()})


def compare_input_profiles(reference: pd.DataFrame, current: pd.DataFrame):
    """Simple drift diagnostic; not a formal statistical hypothesis test."""
    ref = profile_numeric_inputs(reference)
    cur = profile_numeric_inputs(current)
    joined = ref.join(cur, lsuffix="_reference", rsuffix="_current")
    joined["mean_shift_in_reference_std"] = (
        joined["mean_current"] - joined["mean_reference"]
    ) / joined["std_reference"].replace(0, np.nan)
    joined["missing_rate_delta"] = joined["missing_rate_current"] - joined["missing_rate_reference"]
    return joined


def run_offline_pipeline(output_dir: Path | str = OUTPUT_DIR, n_samples: int = 2_000, quick: bool = True):
    """Run the complete offline project using deterministic synthetic data."""
    import json
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    housing = load_housing_data(use_real=False, synthetic_samples=n_samples)
    train_set, test_set = stratified_train_test_split(housing)
    X_train = train_set.drop(columns=TARGET)
    y_train = train_set[TARGET].copy()
    X_test = test_set.drop(columns=TARGET)
    y_test = test_set[TARGET].copy()

    # Model selection on training data only.
    baseline = evaluate_regressors(X_train, y_train, cv=3)
    baseline.to_csv(output_dir / "baseline_model_comparison.csv", index=False)

    # Lightweight tuning; no test data is touched during selection.
    search = tune_random_forest(X_train, y_train, quick=quick)
    results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
    results.to_csv(output_dir / "hyperparameter_search_results.csv", index=False)
    best_model = search.best_estimator_

    # Final evaluation exactly once on the held-out test set.
    y_pred = best_model.predict(X_test)
    final_rmse, ci = confidence_interval_rmse(y_test, y_pred)
    summary = {
        "dataset_mode": "synthetic_offline_teaching_sample",
        "n_samples": int(len(housing)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "baseline_models": baseline.to_dict(orient="records"),
        "best_params": search.best_params_,
        "best_cv_rmse": float(-search.best_score_),
        "final_test_rmse": final_rmse,
        "test_rmse_95pct_ci": list(ci),
        "feature_count_after_preprocessing": int(best_model.named_steps["preprocessing"].transform(X_train.iloc[:5]).shape[1]),
    }
    (output_dir / "project_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame({"actual": y_test.to_numpy(), "predicted": y_pred, "residual": y_test.to_numpy()-y_pred}).to_csv(output_dir / "test_predictions.csv", index=False)
    # Feature importance.
    names = best_model.named_steps["preprocessing"].get_feature_names_out()
    importances = best_model.named_steps["model"].feature_importances_
    importance_df = pd.DataFrame({"feature": names, "importance": importances}).sort_values("importance", ascending=False)
    importance_df.to_csv(output_dir / "feature_importance.csv", index=False)
    save_model(best_model, output_dir / "final_housing_model.joblib")
    drift = compare_input_profiles(X_train, X_test)
    drift.to_csv(output_dir / "input_profile_diagnostic.csv")
    return summary, baseline, importance_df
