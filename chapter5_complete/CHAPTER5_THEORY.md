# Chapter 5 — Support Vector Machines: Theory Companion

Bilingual concept and equation reference aligned with the uploaded *Hands-On Machine Learning, 3rd Edition*, Chapter 5.

## 1. Linear SVM Classification

A linear SVM uses the decision function

\[
f(\mathbf{x})=\mathbf{w}^T\mathbf{x}+b.
\]

For binary labels \(t_i\in\{-1,+1\}\), the predicted class is the sign of \(f(\mathbf{x})\). The geometric margin width is \(2/\|\mathbf{w}\|\). Maximizing the margin is therefore equivalent to minimizing \(\frac12\|\mathbf{w}\|^2\), subject to the classification constraints.

**Support vectors** are the training samples that determine the margin. Non-support-vector samples do not determine the final boundary when they remain away from the margin.

### Hard-margin primal

\[
\min_{\mathbf{w},b}\;\frac12\mathbf{w}^T\mathbf{w}
\quad\text{subject to}\quad
 t_i(\mathbf{w}^T\mathbf{x}_i+b)\ge 1.
\]

Hard margin requires linear separability and is sensitive to outliers or contradictory labels.

### Soft-margin primal

\[
\min_{\mathbf{w},b,\boldsymbol{\zeta}}
\frac12\mathbf{w}^T\mathbf{w}+C\sum_{i=1}^{m}\zeta_i
\]

subject to

\[
t_i(\mathbf{w}^T\mathbf{x}_i+b)\ge 1-\zeta_i,\qquad \zeta_i\ge0.
\]

`C` balances a wide margin against margin violations. Smaller `C` means stronger regularization and tolerates more violations; larger `C` penalizes violations more heavily. A margin violation is not automatically a classification error:

- \(t_if(\mathbf{x}_i)\ge1\): outside/on the margin, hinge loss 0.
- \(0<t_if(\mathbf{x}_i)<1\): correct side but inside the margin.
- \(t_if(\mathbf{x}_i)<0\): misclassified.

Hinge loss:

\[
L_{\mathrm{hinge}}=\max(0,1-t_if(\mathbf{x}_i)).
\]

Squared hinge loss:

\[
L_{\mathrm{squared}}=\max(0,1-t_if(\mathbf{x}_i))^2.
\]

Feature scaling matters because the SVM margin is defined by distances in feature space. Put the scaler inside a training pipeline to avoid data leakage.

## 2. Nonlinear SVM Classification

Nonlinear boundaries can be modeled by expanding features or using a kernel.

### Polynomial kernel

\[
K(\mathbf{a},\mathbf{b})=(\gamma\mathbf{a}^T\mathbf{b}+r)^d.
\]

A polynomial kernel behaves like an implicit polynomial feature expansion without explicitly creating every feature.

### Gaussian RBF kernel

\[
K(\mathbf{a},\mathbf{b})=\exp(-\gamma\|\mathbf{a}-\mathbf{b}\|^2).
\]

- Larger `gamma`: narrower influence around each sample; more irregular boundary and higher overfitting risk.
- Smaller `gamma`: wider influence; smoother boundary and higher underfitting risk.
- Larger `C`: stronger penalty for training margin violations; can fit the training data more tightly.

Rule of thumb from the chapter: try a linear model first; for a not-too-large nonlinear dataset, try the RBF kernel next, then tune hyperparameters.

## 3. SVM Regression

SVM Regression tries to fit as many points as possible inside an \(\epsilon\)-wide tube around the prediction function. The epsilon-insensitive loss is

\[
L_\epsilon(y,f(\mathbf{x}))=
\max(0,|y-f(\mathbf{x})|-\epsilon).
\]

Errors within the tube incur zero epsilon-insensitive loss. Reducing epsilon generally increases the number of support vectors. Use `LinearSVR` for linear regression at larger sample counts; kernelized `SVR` is more flexible but becomes slow as the training set grows.

## 4. Under the Hood: Dual Problem and Kernel Trick

For hard-margin linear SVM, the dual objective can be written as

\[
\max_{\boldsymbol{\alpha}}
\sum_i\alpha_i-\frac12\sum_i\sum_j
\alpha_i\alpha_jt_it_j\mathbf{x}_i^T\mathbf{x}_j
\]

subject to

\[
\alpha_i\ge0,\qquad \sum_i\alpha_it_i=0.
\]

For soft margin, add \(\alpha_i\le C\):

\[
0\le\alpha_i\le C.
\]

Recover the primal weight vector from

\[
\mathbf{w}=\sum_i\alpha_it_i\mathbf{x}_i.
\]

A sample with \(\alpha_i>0\) is a support vector. For a soft-margin SVM:

- \(\alpha_i=0\): not a support vector; its margin constraint is inactive.
- \(0<\alpha_i<C\): free support vector, typically exactly on the margin.
- \(\alpha_i=C\): bound support vector; it may be on the margin, inside the margin, or misclassified.

The kernel trick replaces inner products with kernel evaluations:

\[
f(\mathbf{x})=\sum_{i:\alpha_i>0}
\alpha_it_iK(\mathbf{x}_i,\mathbf{x})+b.
\]

This avoids explicitly constructing the high-dimensional feature map.

## 5. Choosing Scikit-Learn classes

The chapter's qualitative comparison:

| Estimator | Typical role | Scaling with samples | Out-of-core |
|---|---|---|---|
| `LinearSVC` | Efficient linear SVM | Roughly linear in sample count for the stated solver | No |
| `SVC` | Kernelized SVM, nonlinear boundaries | Usually between quadratic and cubic in sample count (plus feature cost) | No |
| `SGDClassifier(loss="hinge")` | Large-scale linear large-margin classification | Roughly linear in samples and features | Yes, via incremental training |

Exact runtime depends on solver, sparsity, tolerance, features, and hardware. `LinearSVC` does not expose `support_vectors_`; `SVC` does.

## 6. Confidence and Probability

`decision_function()` returns signed decision scores (confidence-like values relative to the boundary), not probabilities. `SVC(probability=True)` enables probability estimates through an additional calibration procedure; this has extra cost and the probabilities need not rank or match the raw decision scores exactly.
