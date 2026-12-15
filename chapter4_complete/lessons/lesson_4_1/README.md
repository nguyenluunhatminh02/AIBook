# Chapter 4 — Lesson 4.1: Linear Regression & the Normal Equation

Bilingual English–Vietnamese lesson based on Chapter 4 of *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow, 3rd Edition*.

## Learning goals
- Express Linear Regression as a weighted sum plus an intercept.
- Understand the MSE objective used to fit the model.
- Derive and use the Normal Equation.
- Understand why `np.linalg.lstsq()` / SVD and the Moore–Penrose pseudoinverse are preferable to explicitly inverting `X.T @ X` in ordinary code.
- Compare a manual solution with scikit-learn.

## Files
- `lesson_4_1_linear_regression.ipynb`: bilingual, cell-by-cell notebook.
- `lesson_4_1_linear_regression.py`: runnable Python script.
- `interactive_lesson_4_1.html`: browser lab; change theta0 and theta1 to see the fitted line and MSE update.
- `outputs/`: generated plots and metrics.
- `lesson_4_1_solutions.json`: machine-readable run summary.

## Run on Linux
```bash
unzip chapter4_lesson_4_1.zip
cd chapter4_lesson_4_1
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab lesson_4_1_linear_regression.ipynb
```

Run the script:
```bash
python lesson_4_1_linear_regression.py --show-data
```

## Dataset
The script reproduces the small synthetic dataset used in the book:
```python
rng = np.random.RandomState(42)
m = 100
X = 2 * rng.rand(m, 1)
y = 4 + 3 * X + rng.randn(m, 1)
```

The exact fitted values can differ slightly if you intentionally change the random generator or data-generation code. The published book example reports approximately an intercept of 4.2151 and a weight of 2.7701.

## Important note
The Normal Equation is shown to understand the mathematics. In practical numerical code, prefer `np.linalg.solve`, `np.linalg.lstsq`, or `np.linalg.pinv` over explicitly calculating a matrix inverse. `LinearRegression` in scikit-learn uses a least-squares approach based on SVD.
