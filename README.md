# LinearBoost and SEFRBoost Classifiers

![Latest Release](https://img.shields.io/badge/release-v0.3.1-green)
[![PyPI Version](https://img.shields.io/pypi/v/linearboost)](https://pypi.org/project/linearboost/)
![Python Versions](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
[![PyPI Downloads](https://static.pepy.tech/badge/linearboost)](https://pepy.tech/projects/linearboost)

**Current release: v0.3.1.** This version fixes `SEFRBoostClassifier` and `SEFRBoostRegressor`, which failed to fit with scikit-learn 1.7 and later. Version 0.3.0 changed LinearBoost's defaults to gradient boosting with quantile scaling and a learning rate of 0.1, which changes the predictions of models trained with default settings, and fixed the RFF and Nyström kernel approximations (details below). Version 0.2.0 added **SEFRBoost**—gradient boosting with linear SEFR splits at tree nodes—via `SEFRBoostClassifier` and `SEFRBoostRegressor` (`from linearboost import …` or `linearboost.sefr_boost`). It is pronounced /sɛfr-buːst/. **LinearBoost security issues were fixed** in v0.2.0; upgrade from earlier versions to stay patched.

## 🧪 Quickstart demos

### LinearBoost

Want to see how LinearBoost works in practice?

➡️ [**Run the demo notebook**](notebooks/demo_linearboost_usage.ipynb)

This Jupyter notebook shows how to:
- Load and prepare data
- Train `LinearBoostClassifier`
- Evaluate using F1 score and cross-validation

### SEFRBoost

- **[`optuna_sefrboost_demo.ipynb`](notebooks/optuna_sefrboost_demo.ipynb)** — Hyperparameter search for **`SEFRBoostClassifier`** with **[Optuna](https://optuna.org/)** on sklearn’s Breast Cancer Wisconsin data: default baseline, then **5-fold stratified CV** optimizing F1 (install `optuna` in addition to `linearboost` and `scikit-learn`).

LinearBoost is a boosting classifier built on the linear classifier SEFR: it trains SEFR classifiers in sequence, by gradient boosting on the log-loss (the default) or with AdaBoost-style sample reweighting (SAMME or SAMME.R), optionally on kernel features. Training and prediction are fast, and memory use is low.

---

## 🚀 Unreleased

### SEFRBoost splits ignore irrelevant features

Up to 0.3.1, each SEFRBoost split combined every feature into its SEFR direction and cut at SEFR's own bias. Irrelevant features then swamped the split directions: on the PMLB Friedman sets with 100 features, the mean R² of `SEFRBoostRegressor` was below zero. Two new parameters of `SEFRBoostClassifier` and `SEFRBoostRegressor` fix this, and both are on by default:

- `feature_screening=3.0`: at each node, only features whose weighted correlation with the residuals has a t statistic of at least 3 enter the SEFR direction. The strongest feature always enters.
- `split_point="best"`: each node cuts its SEFR direction where the loss falls most (squared error for the regressor, the Newton gain of the log loss for the classifier) instead of at SEFR's bias.

Models trained with default settings give different predictions. `split_point="sefr", feature_screening=None` restores the 0.3.1 behavior.

Mean scores over 5-fold cross-validation, with inputs scaled by `MinMaxScaler` and default settings otherwise:

| Model and datasets | 0.3.1 | Unreleased | HistGradientBoosting |
|---|---|---|---|
| `SEFRBoostRegressor`, 62 PMLB Friedman sets, R² | 0.433 | 0.742 | 0.844 |
| `SEFRBoostRegressor`, 57 other regression sets (as in 0.3.1), R² | 0.596 | 0.669 | 0.604 |
| `SEFRBoostClassifier`, 53 benchmark sets, ROC AUC | 0.841 | 0.875 | 0.856 |
| `SEFRBoostClassifier`, 53 benchmark sets, accuracy | 83.5% | 85.8% | 84.9% |

The new defaults scored higher on 60 of the 62 Friedman sets, 48 of the 57 other regression sets and 41 of the 53 classification sets (by ROC AUC). Fitting takes about 20% longer for the regressor and 5% longer for the classifier.

### Python 3.14

Releases up to 0.3.1 required Python below 3.14, so on Python 3.14 `pip install linearboost` installed the old 0.0.5. That upper limit is gone. CI now also runs the tests on Python 3.14, with current releases of NumPy, SciPy and scikit-learn; Python 3.11 to 3.13 keep the older versions pinned in `uv.lock`.

### Fixes

- `LinearBoostClassifier.fit` raises a clear `ValueError` when all sample weights are zero.
- Two tests passed an estimator class to `is_classifier`, which newer scikit-learn versions reject. They now pass an instance.
- The Optuna notebook scales features with `MinMaxScaler` instead of `StandardScaler`.

---

## 🚀 New in Version 0.3.1

### Fixes

- `SEFRBoostClassifier` and `SEFRBoostRegressor` work again with scikit-learn 1.7 and later. Their internal tree class called `check_is_fitted`, which now needs scikit-learn's estimator tags, so `fit` raised an `AttributeError`.
- The SEFRBoost docstrings recommended `StandardScaler`. They now recommend `MinMaxScaler`.

### Scale SEFRBoost inputs to [0, 1]

SEFR splits assume non-negative features. With standardized inputs, most tree nodes had a zero or negative SEFR denominator, which flips or inflates the split weights. Use `MinMaxScaler` instead:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from linearboost import SEFRBoostRegressor

model = make_pipeline(MinMaxScaler(), SEFRBoostRegressor())
```

On 57 regression datasets (PMLB, diabetes and California housing, 5-fold cross-validation), the mean R² of `SEFRBoostRegressor` was 0.596 with `MinMaxScaler` and 0.469 with `StandardScaler`. For `SEFRBoostClassifier` on the 53 benchmark datasets, mean accuracy was 83.5% and 82.2%.

---

## 🚀 New in Version 0.3.0

### New defaults

| Parameter | 0.2 default | New default |
|---|---|---|
| `boosting_type` | `'adaboost'` | `'gradient'` |
| `scaler` | `'minmax'` | `'quantile-uniform'` |
| `learning_rate` | `1.0` | `0.1` |

With the linear kernel, the old default (`boosting_type='adaboost'` with `algorithm='SAMME.R'`) adds up linear SEFR scores, so the whole ensemble is one linear classifier. It was also less accurate than a single SEFR model. In the [benchmark](https://github.com/LinearBoost/linearboost-classifier/blob/main/benchmarks/README.md) on 53 PMLB datasets, the new defaults are 9.3 points more accurate (49 wins, 2 ties, 2 losses). The gain is 13.9 points on the 12 datasets that were not used to choose them. To keep the 0.2 behaviour:

```python
LinearBoostClassifier(boosting_type="adaboost", scaler="minmax", learning_rate=1.0)
```

### Fixes

- With `kernel_approx='rff'` or `'nystrom'`, the approximate features are now min-max scaled before SEFR sees them. RFF features are signed, which flipped SEFR's weights. RFF models predicted worse than chance on their own training data on 33 of the 53 benchmark datasets with the 0.2 defaults. With the new defaults, RFF improves from 65.4% to 84.0% accuracy and Nyström from 81.1% to 83.9%.
- `boosting_type='gradient'` now validates its parameters and sets `n_features_in_` and `feature_names_in_`, as the AdaBoost mode does.
- The quantile scalers no longer warn on datasets with fewer than 1,000 rows. They now give the same model on every fit for datasets with more than 10,000 rows.
- The docstring gives the actual default of `algorithm`, which is `'SAMME.R'`, not `'SAMME'`.

### Benchmark

[`benchmarks/`](https://github.com/LinearBoost/linearboost-classifier/blob/main/benchmarks/README.md) compares LinearBoost with SEFR, logistic regression, random forest, HistGradientBoosting, XGBoost and LightGBM at default settings, on the same cross-validation splits.

---

## 🚀 New in Version 0.2.0

### SEFRBoost

SEFRBoost provides binary classification and regression with shallow trees whose internal nodes use **SEFR** hyperplane splits on pseudo-residuals—an oblique-split GBDT-style alternative that lives alongside `LinearBoostClassifier`.

```python
from linearboost import SEFRBoostClassifier, SEFRBoostRegressor
# or: from linearboost.sefr_boost import SEFRBoostClassifier, SEFRBoostRegressor
```

Hands-on examples: [`notebooks/optuna_sefrboost_demo.ipynb`](notebooks/optuna_sefrboost_demo.ipynb) (Optuna tuning).

### Security updates

LinearBoost-related security issues are addressed in v0.2.0. Upgrade from older releases.

---

## 🚀 New in Version 0.1.9

### Security Updates

Version 0.1.9 included security updates. For the latest fixes, use **v0.2.0** or newer.

---

## 🚀 New in Version 0.1.7

### Gradient Boosting Mode

LinearBoost now supports **gradient boosting** in addition to AdaBoost via the `boosting_type` parameter:

- **`boosting_type='adaboost'`** (the default before 0.3.0): Classic AdaBoost (SAMME or SAMME.R) that reweights samples by classification error.
- **`boosting_type='gradient'`** (the default from 0.3.0): Fits each base estimator to pseudo-residuals (negative gradient of log-loss). Often better for highly non-linear or XOR-like patterns and smoother decision boundaries.

```python
# Gradient boosting for complex non-linear patterns
clf = LinearBoostClassifier(
    boosting_type='gradient',
    n_estimators=200,
    kernel='rbf'
)
```

### Class Weighting & Custom Loss

- **`class_weight`**: Use `'balanced'` or a dict of class weights for imbalanced data. Weights are applied in the boosting loop.
- **`loss_function`**: Optional callable `(y_true, y_pred, sample_weight) -> float` for custom optimization objectives.

```python
clf = LinearBoostClassifier(
    class_weight='balanced',  # Adjust for imbalanced classes
    n_estimators=200
)
```

### Default Algorithm

The default **`algorithm`** is now **`'SAMME.R'`** for faster convergence and typically lower test error with fewer iterations (when using `boosting_type='adaboost'`).

---

## 🚀 New in Version 0.1.5

Version 0.1.5 introduced major architectural improvements designed for **scalability**, **robustness on imbalanced data**, and **training speed**.

### ⚡ Scalable Kernel Approximation

LinearBoost now supports **Kernel Approximation** via `kernel_approx='rff'` or `kernel_approx='nystrom'`.

**Why it matters:** Previously, non-linear kernels required computing a full \(O(n^2)\) kernel matrix, which is memory-intensive for large datasets.

**New Capability:** You can now map inputs to a lower-dimensional feature space using:
- **Random Fourier Features (RFF)** — for RBF kernels
- **Nyström Approximation** — for any kernel type

This enables linear time complexity while retaining non-linear decision boundaries.

```python
# Example: Using kernel approximation for scalable non-linear classification
clf = LinearBoostClassifier(
    kernel='rbf',
    kernel_approx='rff',  # or 'nystrom'
    n_components=256
)
```

### 🎯 Stochastic Boosting & Regularization

Advanced regularization techniques to prevent overfitting and reduce variance:

- **Subsampling (`subsample`)**: Enables Stochastic Gradient Boosting by training each estimator on a random fraction of the training data.
- **Shrinkage (`shrinkage`)**: Scales the contribution of each new estimator (learning rate decay), effectively "slowing down" learning for better generalization.

```python
clf = LinearBoostClassifier(
    subsample=0.8,    # Use 80% of data per iteration
    shrinkage=0.9     # Scale each estimator's contribution by 0.9
)
```

### ⚖️ Optimized for Imbalanced Data

The internal boosting logic has been overhauled to prioritize **F1-Score optimization**:

- **Adaptive Class Weighting**: The algorithm dynamically adjusts sample weights based on class frequencies within the boosting loop, aggressively correcting errors on minority classes.
- **F1-Based Estimator Weighting**: Estimators are rewarded not just for accuracy, but specifically for their F1 performance.

### ⏱️ Early Stopping

Training can now stop automatically when validation scores plateau:

- **Standard validation splits** via `validation_fraction`
- **Out-of-Bag (OOB) Evaluation**: When using subsampling (`subsample < 1.0`), LinearBoost utilizes unused samples for validation without reducing training set size.

```python
clf = LinearBoostClassifier(
    n_estimators=500,
    early_stopping=True,
    validation_fraction=0.1,  # 10% held out for validation
    n_iter_no_change=5,       # Stop after 5 iterations with no improvement
    tol=1e-4
)

# Or with OOB evaluation (automatic when subsampling)
clf = LinearBoostClassifier(
    n_estimators=500,
    subsample=0.8,            # Enables OOB evaluation
    early_stopping=True,
    n_iter_no_change=5
)
```

---

## 🚀 New Major Release (v0.1.3)
The `LinearBoost` and `SEFR` classifiers use kernels to solve non-linear problems. Kernels work by projecting data into a different perspective, allowing a simple linear model to capture complex, curved patterns.

---

### Linear Kernel

This is the default setting and performs no transformation. It's the fastest option and works best when the data is already simple and doesn't require complex boundaries.

---

### Polynomial Kernel

This kernel creates feature interactions to model curved or complex relationships in the data.

* **`degree`**: Sets the complexity of the feature combinations.
* **`coef0`**: Balances the influence between high-degree and low-degree feature interactions.

---

### RBF Kernel

A powerful and flexible kernel that can handle very complex boundaries. It works by considering the distance between data points, making it a strong general-purpose choice.

* **`gamma`**: Controls the reach of a single training point's influence. Small values create smoother boundaries, while large values create more complex ones.

---

### Sigmoid Kernel

Inspired by neural networks, this kernel is useful for certain classification tasks that follow a sigmoid shape.

* **`gamma`**: Scales the data's influence.
* **`coef0`**: Shifts the decision boundary.

## 🚀 New Major Release (v0.1.2)
Version 0.1.2 of **LinearBoost Classifier** is released. Here are the changes:

- The codebase is refactored into a new structure.
- SAMME.R algorithm is returned to the classifier.
- Both SEFR and LinearBoostClassifier classes are refactored to fully adhere to Scikit-learn's conventions and API. Now, they are standard Scikit-learn estimators that can be used in Scikit-learn pipelines, grid search, etc.
- Added unit tests (using pytest) to ensure the estimators adhere to Scikit-learn conventions.
- Added fit_intercept parameter to SEFR similar to other linear estimators in Scikit-learn (e.g., LogisticRegression, LinearRegression, etc.).
- Removed random_state parameter from LinearBoostClassifier as it doesn't affect the result, since SEFR doesn't expose a random_state argument. According to Scikit-learn documentation for this parameter in AdaBoostClassifier:
  > it is only used when estimator exposes a random_state.
- Added docstring to both SEFR and LinearBoostClassifier classes.
- Used uv for project and package management.
- Used ruff and isort for formatting and lining.
- Added a GitHub workflow (*.github/workflows/ci.yml*) for CI on PRs.
- Improved Scikit-learn compatibility.


## Get Started and Documentation

The documentation is available at https://linearboost.readthedocs.io/.

## Recommended Parameters for LinearBoost

Suggested starting values for the main parameters:

- **`n_estimators`**:
  A range of 10 to 200 is suggested, with higher values potentially improving performance at the cost of longer training times. When using `early_stopping=True`, you can set a higher value (e.g., 500) and let training stop automatically.

- **`learning_rate`**:
  Values between 0.01 and 1 typically perform well. Adjust based on the dataset's complexity and noise. The default is 0.1 (1.0 before 0.3.0).

- **`algorithm`** (when `boosting_type='adaboost'`):
  Use either `SAMME` or `SAMME.R` (default). SAMME.R typically converges faster with lower test error.
  - `SAMME`: May be better for datasets with clearer separations between classes.
  - `SAMME.R`: Uses class probabilities; often better for nuanced boundaries.

  **Note:** As of scikit-learn v1.6, the `algorithm` parameter is deprecated and will be removed in v1.8. LinearBoostClassifier will only implement the 'SAMME' algorithm in newer versions.

- **`boosting_type`** *(new in v0.1.7)*:
  - `'gradient'`: Gradient boosting on pseudo-residuals (the default from 0.3.0).
  - `'adaboost'`: Classic AdaBoost (the default before 0.3.0). With `kernel='linear'` and `algorithm='SAMME.R'`, the ensemble is a single linear classifier.

- **`class_weight`** *(new in v0.1.7)*:
  Use `'balanced'` for imbalanced datasets so class weights are adjusted automatically.

- **`scaler`**:
  The default is `quantile-uniform` (`minmax` before 0.3.0). Whatever the choice, the scaled features are min-max scaled to [0, 1] afterwards, because SEFR expects non-negative features.
  The following scaling methods are recommended based on dataset characteristics:
  - `minmax`: Best for datasets where features are on different scales but bounded.
  - `robust`: Effective for datasets with outliers.
  - `quantile-uniform`: Normalizes features to a uniform distribution.
  - `quantile-normal`: Normalizes features to a normal (Gaussian) distribution.

- **`kernel`** *(new in v0.1.3)*:
  Choose based on data complexity:
  - `linear`: Fastest, for linearly separable data.
  - `rbf`: Most flexible, works well for complex non-linear patterns.
  - `poly`: For polynomial relationships.
  - `sigmoid`: For sigmoid-like decision boundaries.

- **`kernel_approx`** *(new in v0.1.5)*:
  For large datasets with non-linear kernels:
  - `None`: Use full kernel matrix (default, exact but \(O(n^2)\) memory).
  - `'rff'`: Random Fourier Features (only with `kernel='rbf'`).
  - `'nystrom'`: Nyström approximation (works with any kernel).

  Before 0.3.0, the approximate features reached SEFR unscaled; RFF features are signed, and `'rff'` models often predicted the wrong class. They are now min-max scaled first.

- **`subsample`** *(new in v0.1.5)*:
  Values in (0, 1] control stochastic boosting. Use `0.8` for variance reduction while maintaining speed.

- **`shrinkage`** *(new in v0.1.5)*:
  Values in (0, 1] scale each estimator's contribution. Use `0.8-0.95` to improve generalization.

- **`early_stopping`** *(new in v0.1.5)*:
  Set to `True` with `n_iter_no_change=5` and `tol=1e-4` to automatically stop training when validation performance plateaus.

These parameters should serve as a solid starting point for most datasets. For fine-tuning, consider using hyperparameter optimization tools like [Optuna](https://optuna.org/).

## Future Developments

These are not yet supported in this current version, but are in the future plans:
- Supporting categorical variables natively
- Adding regression support (`LinearBoostRegressor`)
- Multi-output classification

## Reference Paper

The paper is written by Hamidreza Keshavarz (Independent Researcher based in Berlin, Germany) and Reza Rawassizadeh (Department of Computer Science, Metropolitan college, Boston University, United States). It will be available soon.

## License

This project is licensed under the terms of the MIT license. See [LICENSE](https://github.com/LinearBoost/linearboost-classifier/blob/main/LICENSE) for additional details.

## Acknowledgments

Some portions of this code are adapted from the scikit-learn project
(https://scikit-learn.org), which is licensed under the BSD 3-Clause License.
See the `licenses/` folder for details. The modifications and additions made to the original code are licensed under the MIT License © 2025 Hamidreza Keshavarz, Reza Rawassizadeh.
The original code from scikit-learn is available at [scikit-learn GitHub repository](https://github.com/scikit-learn/scikit-learn)

Special Thanks to:
- **Mehdi Samsami** – for software engineering, refactoring, and ensuring compatibility.
