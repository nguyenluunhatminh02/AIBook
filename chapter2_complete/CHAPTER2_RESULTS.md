# Chapter 2 — Offline validation results

These results are from the included deterministic **synthetic offline teaching sample**, not the original California housing dataset from the book. They only validate that the code runs end-to-end.

- Samples: 2000
- Training rows: 1600
- Test rows: 400
- Prepared feature count: 22
- Best CV RMSE: 45473.63
- Held-out test RMSE: 43314.32
- Approximate 95% RMSE interval: 40421.13 to 46025.99

## Baseline comparison

| Model | Mean CV RMSE | Std. dev. |
|---|---:|---:|
| RandomForest | 44982.33 | 1775.55 |
| LinearRegression | 52861.72 | 1655.13 |
| DecisionTree | 63003.03 | 290.55 |

Selected exercise smoke tests (RandomizedSearchCV, SelectFromModel, KNN feature adder, and StandardScalerClone) passed. The SVR search is included but not run during packaging because it is intentionally slower. To reproduce with the original book data, run `python run_chapter2.py --real` from the package root.
