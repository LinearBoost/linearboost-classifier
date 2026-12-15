"""Smoke tests for SEFRBoostClassifier and SEFRBoostRegressor."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from linearboost.sefr_boost import SEFRBoostClassifier, SEFRBoostRegressor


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
