# Chapter 2 — Exercise Notes and Solutions

These notes follow the six exercises at the end of Chapter 2. Numerical results depend on the dataset and cross-validation setup; do not treat synthetic-sample results as the book's California census results.

## 1. Try an SVR regressor

Use `SVR` inside the same preprocessing pipeline. Search both `kernel="linear"` and `kernel="rbf"`, varying `C` and `gamma`, and restrict the search to up to 5,000 training rows with 3-fold CV as the book suggests. The script is `exercises/chapter2_exercises.py --include-svr --exercise 1`. Compare the best cross-validation RMSE to the Random Forest baseline. Kernel SVR can be expensive on large datasets.

## 2. Replace GridSearchCV with RandomizedSearchCV

`exercise_2_randomized_search()` samples `n_clusters`, `n_estimators`, and `max_features` from distributions. Randomized search is useful when the hyperparameter space is broad because it samples a fixed number of candidate configurations rather than evaluating every combination in a grid.

## 3. Add SelectFromModel

The implementation first transforms the housing data, then uses a Random Forest inside `SelectFromModel` to retain features whose model-based importance passes the median threshold. It trains a downstream Random Forest on those selected features. Feature selection must remain inside the pipeline so it is re-fitted within each CV fold.

## 4. Add a KNN local-price feature

`KNNPriceFeatureAdder.fit(X, y)` trains a `KNeighborsRegressor` on geographic coordinates and house values. `fit_transform(X, y)` generates leave-one-out estimates for training rows, so a row cannot use its own target as its nearest-neighbor feature; `transform(X)` predicts from the complete training reference set for new rows. Exercise 4 adds this output as an additional feature alongside the standard preprocessing output. The target values used in `fit()` must come only from the current training fold; placing this transformer inside a full CV pipeline ensures that separation.

## 5. Automatically explore preparation options

Exercise 5 uses GridSearchCV to jointly test the number of geographic clusters and Random Forest settings. It is a compact search to keep runtime manageable; expand the parameter grid when using the original dataset and more compute.

## 6. Implement StandardScalerClone

The clone computes per-feature mean and population standard deviation (`ddof=0`), replaces zero standard deviations with 1, and supports `transform()`, `inverse_transform()`, and `get_feature_names_out()`. For a DataFrame, it records `feature_names_in_`; for a NumPy array, it generates `x0`, `x1`, etc. The script verifies that inverse-transforming the transformed input reconstructs the original values within floating-point tolerance.
