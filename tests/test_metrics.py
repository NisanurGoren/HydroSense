"""Yapay etiketlerle sınıflandırma metriklerini sınar."""

import math

import numpy as np
import pytest

from src.metrics import score


@pytest.mark.parametrize("container", [list, np.array])
def test_classification_metrics(container):
    y_true = container([0, 1, 2, 2])
    y_pred = container([0, 1, 0, 2])

    result = score(y_true, y_pred)

    assert result == pytest.approx({
        "accuracy": 0.75,
        "precision_macro": 5 / 6,
        "recall_macro": 5 / 6,
        "f1_macro": 7 / 9,
        "recall_2": 0.5,
    })
    np.testing.assert_array_equal(y_true, [0, 1, 2, 2])
    np.testing.assert_array_equal(y_pred, [0, 1, 0, 2])


def test_perfect_predictions():
    result = score([0, 1, 2], [0, 1, 2])
    assert all(value == pytest.approx(1.0) for value in result.values())


def test_unpredicted_class():
    result = score([0, 1, 2], [0, 0, 2])
    assert result == pytest.approx({
        "accuracy": 2 / 3,
        "precision_macro": 1 / 2,
        "recall_macro": 2 / 3,
        "f1_macro": 5 / 9,
        "recall_2": 1.0,
    })


def test_all_severe_leaks_missed():
    result = score([0, 1, 2, 2], [2, 1, 0, 1])
    assert result["recall_2"] == pytest.approx(0.0)


def test_absent_class_counts_toward_macro_average():
    result = score([0, 2], [0, 2])
    assert result == pytest.approx({
        "accuracy": 1.0,
        "precision_macro": 2 / 3,
        "recall_macro": 2 / 3,
        "f1_macro": 2 / 3,
        "recall_2": 1.0,
    })


def test_score_contract():
    result = score([0, 1, 2], [0, 0, 0])
    assert set(result) == {"accuracy", "precision_macro", "recall_macro", "f1_macro", "recall_2"}
    for value in result.values():
        assert type(value) is float
        assert math.isfinite(value)
        assert 0 <= value <= 1
