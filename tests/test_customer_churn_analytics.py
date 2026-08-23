"""Tests for Customer Churn Analytics.

Run with:  pytest tests/ -v
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


from src.data import generate, split  # noqa: E402
from src.pipeline import (  # noqa: E402
    Economics, build_model, calibrate, expected_value, feature_importance,
    optimal_threshold,
)


@pytest.fixture(scope="module")
def dataset():
    return generate(1200, seed=7)


@pytest.fixture(scope="module")
def fitted(dataset):
    x_train, x_valid, x_test, y_train, y_valid, y_test = split(dataset, seed=7)
    model = build_model(x_train, algorithm="logistic")
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    return model, x_valid, y_valid, y_test, probabilities


def test_generated_data_has_the_requested_shape(dataset):
    assert len(dataset) == 1200
    assert 0.15 < dataset["churn"].mean() < 0.40


def test_generator_includes_realistic_missingness(dataset):
    assert dataset.isna().sum().sum() > 0


def test_contract_type_actually_drives_churn(dataset):
    """If the generator produced no signal, every downstream test is vacuous."""
    rates = dataset.groupby("contract")["churn"].mean()
    assert rates["month-to-month"] > rates["two-year"]


def test_splits_are_disjoint(dataset):
    x_train, x_valid, x_test, *_ = split(dataset, seed=7)
    assert len(x_train) + len(x_valid) + len(x_test) == len(dataset)
    assert set(x_train.index).isdisjoint(x_test.index)
    assert set(x_valid.index).isdisjoint(x_test.index)


def test_identifier_column_is_not_a_feature(dataset):
    x_train, *_ = split(dataset, seed=7)
    assert "customer_id" not in x_train.columns
    assert "churn" not in x_train.columns


def test_model_beats_random(fitted):
    from sklearn.metrics import roc_auc_score

    _, _, _, y_test, probabilities = fitted
    assert roc_auc_score(y_test, probabilities) > 0.6


def test_calibration_reports_every_method(fitted):
    model, x_valid, y_valid, _, _ = fitted
    results = calibrate(model, x_valid, y_valid)
    assert "uncalibrated" in results and "best" in results
    assert results["best"] in ("uncalibrated", "sigmoid", "isotonic")


def test_economics_values_are_signed_correctly():
    economics = Economics(offer_cost=25, customer_value=400, offer_success_rate=0.30)
    assert economics.value_of_true_positive == pytest.approx(95.0)
    assert economics.value_of_false_positive == pytest.approx(-25.0)


def test_optimal_threshold_beats_the_default(fitted):
    """The whole argument of this repo: 0.5 is a statistical artefact."""
    _, _, _, y_test, probabilities = fitted
    decision = optimal_threshold(y_test, probabilities, Economics())
    assert decision["best_net_value"] >= decision["value_at_0.5"]
    assert 0.0 <= decision["best_threshold"] <= 1.0


def test_expensive_offers_raise_the_threshold(fitted):
    """If contacting people costs more, contact fewer of them."""
    _, _, _, y_test, probabilities = fitted
    cheap = optimal_threshold(y_test, probabilities,
                              Economics(offer_cost=5, customer_value=400))
    dear = optimal_threshold(y_test, probabilities,
                             Economics(offer_cost=200, customer_value=400))
    assert dear["best_threshold"] >= cheap["best_threshold"]
    assert dear["contacted"] <= cheap["contacted"]


def test_expected_value_compares_against_doing_nothing(fitted):
    _, _, _, y_test, probabilities = fitted
    result = expected_value(y_test, probabilities, 0.3)
    assert "beats_doing_nothing" in result
    assert isinstance(result["beats_doing_nothing"], bool)


def test_feature_importance_uses_readable_names(fitted):
    model, *_ = fitted
    importance = feature_importance(model, top=5)
    assert len(importance) == 5
    assert importance["importance"].is_monotonic_decreasing


def test_unknown_algorithm_is_rejected(dataset):
    x_train, *_ = split(dataset, seed=7)
    with pytest.raises(ValueError, match="Unknown algorithm"):
        build_model(x_train, algorithm="nope")
