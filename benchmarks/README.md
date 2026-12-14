# Default-settings benchmark

`run_benchmark.py` compares `LinearBoostClassifier` with other classifiers on 53
binary classification datasets from [PMLB](https://epistasislab.github.io/pmlb/).
Every model runs with its library defaults, with no tuning, on the same splits.

## Setup

- **Datasets** ([`datasets.txt`](datasets.txt)):
  - 41 "development" datasets (42 to 2,099 rows, up to 60 features) were used to choose LinearBoost's new defaults.
  - 12 "held-out" datasets (476 to 48,842 rows, 5 to 168 features) were not looked at when choosing them.
  - Preprocessing: rows with missing values are dropped, classes with fewer than 10 samples are dropped (this makes `lymphography` binary), constant columns are dropped, and the minority class is labelled 1.
- **Models:**
  - `LinearBoost` is `LinearBoostClassifier()` with the defaults of the installed version.
  - `LinearBoost (0.2 defaults)` is `LinearBoostClassifier(boosting_type="adaboost", scaler="minmax", learning_rate=1.0)`.
  - The two RBF rows use the defaults plus `kernel="rbf"` and `kernel_approx="nystrom"` or `"rff"`.
  - `SEFR` is a single SEFR model on min-max scaled features.
  - The other models are scikit-learn's `LogisticRegression` (after `StandardScaler`), `RandomForestClassifier` and `HistGradientBoostingClassifier`, plus XGBoost and LightGBM when installed.
- **Protocol:**
  - 3 × stratified 5-fold cross-validation, with the same splits for every model.
  - Metrics: accuracy, balanced accuracy, weighted F1, ROC AUC, and fit time.
  - Each model gets one thread.

## Results

From [`results/summary.md`](results/summary.md) (scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0). The per-dataset numbers are in [`results/per_dataset.csv`](results/per_dataset.csv).

| Model | Accuracy | Balanced accuracy | Weighted F1 | ROC AUC | Mean rank (accuracy) | Fit time, all datasets (s) |
|---|---|---|---|---|---|---|
| Random forest | 85.34 | 79.21 | 84.50 | 86.78 | 4.02 | 10.80 |
| XGBoost | 85.15 | 80.06 | 84.65 | 86.35 | 4.77 | 1.23 |
| HistGradientBoosting | 84.99 | 79.16 | 83.97 | 85.46 | 4.59 | 3.77 |
| LightGBM | 84.80 | 79.21 | 83.33 | 85.00 | 3.97 | 1.35 |
| LinearBoost (RBF, RFF) | 83.99 | 74.25 | 82.50 | 85.31 | 5.15 | 17.61 |
| LinearBoost (RBF, Nystroem) | 83.91 | 73.61 | 82.15 | 85.88 | 4.94 | 18.00 |
| Logistic regression | 82.79 | 74.77 | 81.57 | 83.90 | 5.19 | 0.14 |
| LinearBoost | 82.64 | 72.03 | 80.75 | 83.76 | 5.50 | 8.51 |
| SEFR | 76.27 | 72.72 | 76.42 | 79.74 | 8.07 | 0.05 |
| LinearBoost (0.2 defaults) | 73.32 | 62.97 | 70.62 | 73.43 | 8.79 | 2.63 |

Fit time is the sum over datasets of the mean time of one fit.

- **New defaults vs 0.2 defaults:**
  - The new defaults are 9.3 points more accurate than the 0.2 defaults (49 wins, 2 ties, 2 losses; Wilcoxon p = 1.6e-9).
  - The gain is 8.0 points on the development datasets and 13.9 points on the held-out ones, where they win on all 12.
  - The 0.2 defaults are 3 points less accurate than a single SEFR model. With the linear kernel, SAMME.R adds up linear functions, so that ensemble is itself a linear classifier.
- **Logistic regression:** with the linear kernel, LinearBoost is level with it (−0.15 points, p = 0.57).
- **Kernel approximations:** the RBF rows add about 1.3 points.
- **Tree ensembles:** they are 2 to 3 points more accurate than LinearBoost at default settings.

## Running it

From the repository root:

```bash
pip install -e . pmlb pandas scipy        # add xgboost lightgbm to include them
python benchmarks/run_benchmark.py --workers 8
```

PMLB datasets are downloaded on first use and cached in `benchmarks/data/`, which is ignored by git. Useful options:

- `--cache-dir`: where the PMLB files are cached.
- `--offline`: fail instead of downloading.
- `--models` / `--datasets`: run a subset.
- `--summarize-only`: rebuild `summary.md` from `per_dataset.csv`.
- `--note`: a line to add to the summary.

The full run took under 3 minutes with 12 worker processes on a laptop.

## Limitations

- **Default settings only.** Tuning can change the order of the models.
- **Small to medium datasets:** at most 48,842 rows and 168 features.
- **Fit times:**
  - They are single-threaded and include Python overhead, which affects LinearBoost and SEFR more than the compiled libraries.
  - LinearBoost's gradient mode always runs all 200 rounds unless `early_stopping=True`. The 0.2 defaults usually stopped early.
