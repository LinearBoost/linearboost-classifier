"""Default-settings benchmark for LinearBoostClassifier.

Every model runs with its library defaults (no tuning) on the same repeated
stratified 5-fold splits of the binary PMLB datasets listed in datasets.txt.
Per-dataset results are written to results/per_dataset.csv and a summary to
results/summary.md.

Usage, from the repository root:

    pip install -e . pmlb pandas scipy        # optional: xgboost lightgbm
    python benchmarks/run_benchmark.py --workers 8

Datasets are downloaded from PMLB on first use and cached in --cache-dir.
XGBoost and LightGBM are included when they are installed.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import os
import platform
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from threadpoolctl import threadpool_limits

from linearboost import SEFR, LinearBoostClassifier

HERE = Path(__file__).resolve().parent
N_SPLITS, N_REPEATS = 5, 3
MIN_CLASS_SIZE = 10  # smaller classes are dropped (this makes lymphography binary)
TIE = 0.005  # accuracy differences up to half a point count as ties
METRICS = ("accuracy", "balanced_accuracy", "f1_weighted", "roc_auc")
REFERENCE = "LinearBoost"


def make_models() -> dict:
    """Model name -> factory taking a seed. Every model uses its defaults."""
    models = {
        "LinearBoost": lambda seed: LinearBoostClassifier(),
        "LinearBoost (0.2 defaults)": lambda seed: LinearBoostClassifier(
            boosting_type="adaboost", scaler="minmax", learning_rate=1.0
        ),
        "LinearBoost (RBF, Nystroem)": lambda seed: LinearBoostClassifier(
            kernel="rbf", kernel_approx="nystrom"
        ),
        "LinearBoost (RBF, RFF)": lambda seed: LinearBoostClassifier(
            kernel="rbf", kernel_approx="rff"
        ),
        "SEFR": lambda seed: make_pipeline(MinMaxScaler(), SEFR()),
        "Logistic regression": lambda seed: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "Random forest": lambda seed: RandomForestClassifier(
            random_state=seed, n_jobs=1
        ),
        "HistGradientBoosting": lambda seed: HistGradientBoostingClassifier(
            random_state=seed
        ),
    }
    if importlib.util.find_spec("xgboost") is not None:
        from xgboost import XGBClassifier

        models["XGBoost"] = lambda seed: XGBClassifier(random_state=seed, n_jobs=1)
    if importlib.util.find_spec("lightgbm") is not None:
        from lightgbm import LGBMClassifier

        models["LightGBM"] = lambda seed: LGBMClassifier(
            random_state=seed, n_jobs=1, verbose=-1
        )
    return models


def read_dataset_list(path: Path) -> dict[str, str]:
    """Dataset name -> role ('development' or 'held-out')."""
    roles = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, role = line.split()
            roles[name] = role
    return roles


def load_dataset(name: str, cache_dir: Path, offline: bool):
    """Numeric features, rows with missing values dropped, minority class = 1."""
    from pmlb import fetch_data

    if offline and not (cache_dir / name / f"{name}.tsv.gz").exists():
        raise FileNotFoundError(f"{name} is not in {cache_dir} and --offline is set")
    frame = fetch_data(name, local_cache_dir=str(cache_dir))
    X = frame.drop(columns=["target"]).apply(pd.to_numeric, errors="coerce")
    keep = ~X.isna().any(axis=1)
    X = X[keep].to_numpy(dtype=np.float64)
    labels = frame["target"].to_numpy()[keep.to_numpy()]
    _, y, counts = np.unique(labels, return_inverse=True, return_counts=True)
    rows = (counts >= MIN_CLASS_SIZE)[y]
    X, y = X[rows], np.unique(y[rows], return_inverse=True)[1]
    X = X[:, np.ptp(X, axis=0) > 0]
    if y.max() != 1:
        raise ValueError(f"{name} does not have exactly two classes")
    if np.mean(y == 1) > 0.5:
        y = 1 - y
    return X, y


def evaluate(name: str, model_name: str, cache_dir: Path, offline: bool) -> dict:
    """Mean metrics of one model on one dataset over all folds."""
    warnings.filterwarnings("ignore")
    # One BLAS/OpenMP thread per worker, so that fit times are comparable.
    with threadpool_limits(limits=1):
        return _evaluate(name, model_name, cache_dir, offline)


def _evaluate(name: str, model_name: str, cache_dir: Path, offline: bool) -> dict:
    X, y = load_dataset(name, cache_dir, offline)
    factory = make_models()[model_name]
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=0)
    folds = []
    for i, (train, test) in enumerate(cv.split(X, y)):
        np.random.seed(i)  # LinearBoost's RFF and Nystroem maps use the global RNG
        model = factory(i)
        start = time.perf_counter()
        model.fit(X[train], y[train])
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        pred = model.predict(X[test])
        predict_seconds = time.perf_counter() - start
        proba = model.predict_proba(X[test])[:, 1]
        folds.append(
            {
                "accuracy": accuracy_score(y[test], pred),
                "balanced_accuracy": balanced_accuracy_score(y[test], pred),
                "f1_weighted": f1_score(y[test], pred, average="weighted"),
                "roc_auc": roc_auc_score(y[test], proba),
                "fit_seconds": fit_seconds,
                "predict_seconds": predict_seconds,
            }
        )
    folds = pd.DataFrame(folds)
    row = {"dataset": name, "model": model_name}
    row.update({"n_samples": len(y), "n_features": X.shape[1]})
    row.update(folds.mean().to_dict())
    row["accuracy_std"] = folds["accuracy"].std()
    return row


def _version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _compare(a: np.ndarray, b: np.ndarray) -> str:
    d = a - b
    try:
        p = wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
    except ValueError:
        p = 1.0
    wins, ties = int((d > TIE).sum()), int((np.abs(d) <= TIE).sum())
    losses = int((d < -TIE).sum())
    return f"{100 * d.mean():+.2f} | {wins}/{ties}/{losses} | {p:.2g}"


def summarize(df: pd.DataFrame, roles: dict[str, str], note: str) -> str:
    """Markdown summary of per-dataset results."""
    import linearboost

    acc = df.pivot(index="dataset", columns="model", values="accuracy")
    acc = acc.dropna(axis=0)
    models = list(acc.mean().sort_values(ascending=False).index)
    datasets = list(acc.index)
    ranks = pd.DataFrame(
        [rankdata(-acc.loc[d, models].to_numpy()) for d in datasets],
        index=datasets,
        columns=models,
    )
    means = df[df.dataset.isin(datasets)].groupby("model").mean(numeric_only=True)
    fit_total = df[df.dataset.isin(datasets)].groupby("model")["fit_seconds"].sum()
    n_dev = sum(roles.get(d) == "development" for d in datasets)

    out = ["# LinearBoost default-settings benchmark", ""]
    if note:
        out += [note, ""]
    out += [
        f"{len(datasets)} binary classification datasets from PMLB "
        f"({n_dev} development, {len(datasets) - n_dev} held-out; see "
        "datasets.txt). Every model uses its library defaults. "
        f"{N_REPEATS} x stratified {N_SPLITS}-fold cross-validation, the same "
        "splits for every model. Scores are means over datasets of the "
        "per-dataset mean over folds.",
        "",
        f"Run on {date.today().isoformat()}: Python {platform.python_version()}, "
        f"linearboost {linearboost.__version__}, scikit-learn "
        f"{_version('scikit-learn')}, numpy {_version('numpy')}, xgboost "
        f"{_version('xgboost')}, lightgbm {_version('lightgbm')}; one thread "
        "per model.",
        "",
        "## All datasets",
        "",
        "| Model | Accuracy | Balanced accuracy | Weighted F1 | ROC AUC "
        "| Mean rank (accuracy) | Fit time, all datasets (s) |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in models:
        out.append(
            f"| {m} | "
            + " | ".join(f"{100 * means.loc[m, k]:.2f}" for k in METRICS)
            + f" | {ranks[m].mean():.2f} | {fit_total[m]:.2f} |"
        )
    out += [
        "",
        "Fit time: the sum over datasets of the mean time of one fit.",
        "",
        f"## {REFERENCE} against each model (accuracy)",
        "",
        f"Mean difference in points ({REFERENCE} minus the other model), "
        f"wins/ties/losses for {REFERENCE} (a tie is within {100 * TIE:.1f} "
        "points), and the Wilcoxon signed-rank p-value over datasets.",
        "",
        "| Other model | Mean difference | W/T/L | p |",
        "|---|---|---|---|",
    ]
    for m in models:
        if m != REFERENCE:
            out.append(f"| {m} | {_compare(acc[REFERENCE], acc[m])} |")
    old = "LinearBoost (0.2 defaults)"
    if old in acc:
        out += [
            "",
            f"## {REFERENCE} against {old}, by dataset role (accuracy)",
            "",
            "| Datasets | n | Mean difference | W/T/L | p |",
            "|---|---|---|---|---|",
        ]
        for label in ("development", "held-out"):
            sub = [d for d in datasets if roles.get(d) == label]
            if sub:
                comparison = _compare(acc.loc[sub, REFERENCE], acc.loc[sub, old])
                out.append(f"| {label} | {len(sub)} | {comparison} |")
        out.append(f"| all | {len(datasets)} | {_compare(acc[REFERENCE], acc[old])} |")
    info = df.drop_duplicates("dataset").set_index("dataset")
    out += [
        "",
        "## Accuracy by dataset",
        "",
        "<details><summary>Show the table</summary>",
        "",
        "| Dataset | Role | Samples | Features | " + " | ".join(models) + " |",
        "|---|---|---|---|" + "---|" * len(models),
    ]
    for d in sorted(datasets, key=lambda d: (roles.get(d, ""), d)):
        cells = " | ".join(f"{100 * acc.loc[d, m]:.1f}" for m in models)
        out.append(
            f"| {d} | {roles.get(d, '')} | {int(info.loc[d, 'n_samples'])} "
            f"| {int(info.loc[d, 'n_features'])} | {cells} |"
        )
    out += ["", "</details>", ""]
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache-dir", type=Path, default=HERE / "data")
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--models", nargs="*", help="subset of model names")
    parser.add_argument("--datasets", nargs="*", help="subset of dataset names")
    parser.add_argument(
        "--offline", action="store_true", help="fail instead of downloading data"
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="rebuild summary.md from an existing per_dataset.csv",
    )
    parser.add_argument("--note", default="", help="line added to the summary")
    args = parser.parse_args()

    roles = read_dataset_list(HERE / "datasets.txt")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "per_dataset.csv"

    if not args.summarize_only:
        names = args.datasets or list(roles)
        models = args.models or list(make_models())
        # Larger datasets are listed last; start them first.
        tasks = [(d, m) for d in reversed(names) for m in models]
        rows = []
        with ProcessPoolExecutor(args.workers) as pool:
            futures = {
                pool.submit(evaluate, d, m, args.cache_dir, args.offline): (d, m)
                for d, m in tasks
            }
            for k, future in enumerate(as_completed(futures), 1):
                d, m = futures[future]
                try:
                    rows.append(future.result())
                    status = f"accuracy {100 * rows[-1]['accuracy']:.1f}"
                except Exception:
                    status = "FAILED: " + traceback.format_exc().splitlines()[-1]
                print(f"[{k}/{len(tasks)}] {d} / {m}: {status}", flush=True)
        df = pd.DataFrame(rows).sort_values(["dataset", "model"])
        df.to_csv(csv_path, index=False, float_format="%.6g")

    df = pd.read_csv(csv_path)
    summary = summarize(df, roles, args.note)
    (args.out_dir / "summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
