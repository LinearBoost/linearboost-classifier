"""Smoke tests for SEFRBoostClassifier and SEFRBoostRegressor."""

import numpy as np
import pytest
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    make_classification,
    make_friedman1,
)
from sklearn.exceptions import NotFittedError
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from linearboost.sefr_boost import (
    SEFRBoostClassifier,
    SEFRBoostRegressor,
    _best_threshold,
    _screened_features,
)

LEGACY = {"split_point": "sefr", "feature_screening": None}  # behavior up to 0.3.1


def test_classifier_fit_predict():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=0, stratify=y
    )
    model = make_pipeline(
        MinMaxScaler(), SEFRBoostClassifier(n_estimators=30, random_state=0)
    )
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)
    assert proba.shape == (len(y_test), 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert set(model.predict(X_test)) <= set(y)
    assert model.score(X_test, y_test) > 0.9


def test_regressor_fit_predict():
    X, y = load_diabetes(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
    model = make_pipeline(
        MinMaxScaler(), SEFRBoostRegressor(n_estimators=30, random_state=0)
    )
    model.fit(X_train, y_train)
    assert model.predict(X_test).shape == y_test.shape
    assert model.score(X_test, y_test) > 0.2


@pytest.mark.parametrize("estimator", [SEFRBoostClassifier(), SEFRBoostRegressor()])
def test_predict_before_fit_raises(estimator):
    with pytest.raises(NotFittedError):
        estimator.predict(np.zeros((2, 3)))


def test_regressor_ignores_irrelevant_features():
    # Friedman #1: 5 informative features out of 50. Up to 0.3.1 every split
    # direction mixed in all 45 noise features (R^2 about 0.55 here).
    X, y = make_friedman1(n_samples=600, n_features=50, noise=1.0, random_state=0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

    def score(**params):
        model = make_pipeline(
            MinMaxScaler(), SEFRBoostRegressor(random_state=0, **params)
        )
        return model.fit(X_train, y_train).score(X_test, y_test)

    new, legacy = score(), score(**LEGACY)
    assert new > 0.7
    assert new > legacy + 0.1


def test_classifier_ignores_irrelevant_features():
    X, y = make_classification(
        n_samples=600, n_features=50, n_informative=5, n_redundant=0, random_state=0
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=0, stratify=y
    )

    def fit(**params):
        model = make_pipeline(
            MinMaxScaler(), SEFRBoostClassifier(random_state=0, **params)
        )
        return model.fit(X_train, y_train)

    new, legacy = fit(), fit(**LEGACY)
    assert new.score(X_test, y_test) > 0.85
    auc_new = roc_auc_score(y_test, new.predict_proba(X_test)[:, 1])
    auc_legacy = roc_auc_score(y_test, legacy.predict_proba(X_test)[:, 1])
    assert auc_new > auc_legacy


@pytest.mark.parametrize(
    "Estimator, output",
    [(SEFRBoostClassifier, "decision_function"), (SEFRBoostRegressor, "predict")],
)
@pytest.mark.parametrize(
    "params",
    [{"split_point": "sefr"}, {"feature_screening": None}, LEGACY],
)
def test_split_options_change_the_model(Estimator, output, params):
    X, y = load_breast_cancer(return_X_y=True)
    X = MinMaxScaler().fit_transform(X)
    default = Estimator(n_estimators=5, random_state=0).fit(X, y)
    other = Estimator(n_estimators=5, random_state=0, **params).fit(X, y)
    a = getattr(default, output)(X)
    b = getattr(other, output)(X)
    assert np.all(np.isfinite(b))
    assert not np.allclose(a, b)


@pytest.mark.parametrize("Estimator", [SEFRBoostClassifier, SEFRBoostRegressor])
@pytest.mark.parametrize(
    "params", [{"split_point": "median"}, {"feature_screening": -1.0}]
)
def test_invalid_split_options(Estimator, params):
    X, y = load_breast_cancer(return_X_y=True)
    with pytest.raises(ValueError):
        Estimator(**params).fit(X, y)


def test_best_threshold_finds_the_sign_change():
    scores = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    residuals = np.array([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0])
    ones = np.ones(6)
    assert _best_threshold(scores, residuals, ones, ones, min_samples_leaf=1) == 2.5
    # Each side must keep min_samples_leaf rows; with ties there is no valid cut.
    assert _best_threshold(scores, residuals, ones, ones, min_samples_leaf=4) is None
    assert _best_threshold(np.zeros(6), residuals, ones, ones, 1) is None


def test_screened_features_keeps_correlated_columns():
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(500, 20))
    residuals = 3 * X[:, 4] - 2 * X[:, 11] + 0.1 * rng.normal(size=500)
    keep = _screened_features(X, residuals, np.ones(500), min_t=3.0)
    assert {4, 11} <= set(keep.tolist())
    assert len(keep) <= 5
    # The strongest column is kept even if nothing passes the threshold.
    keep = _screened_features(X, residuals, np.ones(500), min_t=1e9)
    assert keep.tolist() == [4]
