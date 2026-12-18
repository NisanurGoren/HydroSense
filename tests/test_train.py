"""Işıl'ın modelleri, anahtar eşleştirmesi ve sızıntı kontrolleri."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import classical, neural, train


@pytest.fixture
def tables(tmp_path, monkeypatch):
    """Üç sınıf, elle atanmış beş iç kat ve ayrı bir dış test üretir."""
    monkeypatch.chdir(tmp_path)
    ids = np.arange(36)
    splits = pd.DataFrame({"cycle_id": ids, "y": ids % 3,
                           "group": ids // 3, "fold": ids // 6 - 1})
    features = pd.DataFrame({"cycle_id": ids, "PS1__mean": ids % 3 * 10.0,
                             "FS1__mean": ids % 3 * 2.0})
    return features.iloc[::-1].copy(), splits


def test_build_fixed_models():
    rf = classical.build("rf")
    assert isinstance(rf, RandomForestClassifier)
    assert (rf.n_estimators, rf.random_state, rf.n_jobs) == (150, 42, 1)
    knn = classical.build("knn")
    assert isinstance(knn, Pipeline)
    assert isinstance(knn[0], StandardScaler)
    assert isinstance(knn[1], KNeighborsClassifier) and knn[1].n_neighbors == 5
    assert classical.build("rf") is not rf
    assert classical.build("knn") is not knn
    with pytest.raises(ValueError, match="Bilinmeyen"):
        classical.build("other")


@pytest.mark.parametrize("name", ["svm", "mlp"])
def test_neural_delegation(name, monkeypatch):
    sentinel = object()
    builder = Mock(return_value=sentinel)
    monkeypatch.setattr(neural, "build", builder)
    assert classical.build(name) is sentinel
    builder.assert_called_once_with(name)


@pytest.mark.parametrize("name", ["rf", "knn"])
@pytest.mark.parametrize("phase", ["cv", "test"])
def test_real_models_and_csv(tables, name, phase):
    features, splits = tables
    before = features.copy(deep=True)
    train.run(features, splits, name, "A", phase)
    runs = pd.read_csv(f"artifacts/runs/A_{name}_{phase}.csv")
    preds = pd.read_csv(f"artifacts/predictions/A_{name}_{phase}.csv")
    assert list(runs) == train.RUN_COLUMNS and list(preds) == train.PRED_COLUMNS
    assert len(runs) == (5 if phase == "cv" else 1)
    expected = splits[splits.fold >= 0] if phase == "cv" else splits[splits.fold == -1]
    assert len(preds) == len(expected) and preds.cycle_id.is_unique
    assert set(preds.cycle_id) == set(expected.cycle_id)
    merged = preds.merge(splits, on="cycle_id", suffixes=("", "_split"))
    assert (merged.y_true == merged.y).all()
    assert (merged.fold == merged.fold_split).all()
    assert (preds.y_true == preds.y_pred).all()
    assert (runs.fit_s >= 0).all()
    pd.testing.assert_frame_equal(features, before)
    # Aynı deney yenilenir, satırlar dosyaya eklenmez.
    train.run(features, splits, name, "A", phase)
    assert len(pd.read_csv(f"artifacts/runs/A_{name}_{phase}.csv")) == len(runs)


@pytest.mark.parametrize("phase", ["cv", "test"])
def test_indices_scaling_and_fit_timer(tables, monkeypatch, phase):
    features, splits = tables
    estimators, calls = [], []
    clock = iter(range(10))
    monkeypatch.setattr(train, "perf_counter", lambda: next(clock))
    # 04'ün metriklerini yalnız bu testte taklit et.
    scorer = Mock(return_value={key: 0.5 for key in train.METRICS})
    monkeypatch.setattr(train, "metrics", SimpleNamespace(score=scorer))

    def builder(name):
        model = classical.build(name)
        original_fit, original_predict = model.fit, model.predict
        record = {}

        def fit(X, y):
            record["fit"] = X.copy()
            assert list(X) == ["PS1__mean", "FS1__mean"]
            np.testing.assert_array_equal(X.index % 3, y)
            return original_fit(X, y)

        def predict(X):
            record["eval"] = X.copy()
            np.testing.assert_allclose(model[0].mean_, record["fit"].mean())
            return original_predict(X)

        model.fit, model.predict = fit, predict
        estimators.append(model)
        calls.append(record)
        return model

    monkeypatch.setattr(train, "classical", SimpleNamespace(build=builder))
    train.run(features, splits, "knn", "C", phase)
    expected_folds = range(5) if phase == "cv" else (-1,)
    for record, k in zip(calls, expected_folds):
        expected_fit = splits[(splits.fold >= 0) & (splits.fold != k)]
        expected_eval = splits[splits.fold == k]
        assert set(record["fit"].index) == set(expected_fit.cycle_id)
        assert set(record["eval"].index) == set(expected_eval.cycle_id)
        assert set(expected_fit.group).isdisjoint(expected_eval.group)
    assert len({id(e) for e in estimators}) == len(calls) == scorer.call_count
    assert (pd.read_csv(f"artifacts/runs/C_knn_{phase}.csv").fit_s == 1).all()


@pytest.mark.parametrize("case", ["duplicate_feature", "duplicate_split", "missing", "extra",
                                  "nan", "inf", "text", "y", "group", "fold",
                                  "duplicate_column", "fractional_id", "label", "bad_fold",
                                  "group_leak", "missing_class", "negative_group"])
def test_invalid_input_before_fit(tables, monkeypatch, case):
    features, splits = tables
    if case == "duplicate_feature":
        features.loc[0, "cycle_id"] = 1
    elif case == "duplicate_split":
        splits.loc[0, "cycle_id"] = 1
    elif case == "missing":
        features = features.iloc[1:]
    elif case == "extra":
        features.loc[0, "cycle_id"] = 50
    elif case in ("nan", "inf"):
        features.loc[0, "PS1__mean"] = float(case)
    elif case == "text":
        features["PS1__mean"] = "bad"
    elif case in ("y", "group", "fold"):
        features[case] = 0
    elif case == "duplicate_column":
        features.columns = ["cycle_id", "x", "x"]
    elif case == "fractional_id":
        features["cycle_id"] = features.cycle_id.astype(float) + 0.5
    elif case == "label":
        splits.loc[0, "y"] = 3
    elif case == "bad_fold":
        splits.loc[0, "fold"] = 5
    elif case == "group_leak":
        splits.loc[0, "group"] = splits.loc[6, "group"]
    elif case == "missing_class":
        splits.loc[splits.fold == 0, "y"] = 0
    else:
        splits.loc[0, "group"] = -1
    builder = Mock()
    monkeypatch.setattr(train, "classical", SimpleNamespace(build=builder))
    with pytest.raises(ValueError):
        train.run(features, splits, "rf", "A", "cv")
    builder.assert_not_called()
    assert not train.OUT.exists()


@pytest.mark.parametrize("name,key,phase", [("bad", "A", "cv"), ("rf", "D", "cv"),
                                           ("rf", "A", "bad")])
def test_invalid_arguments(tables, name, key, phase):
    with pytest.raises(ValueError):
        train.run(*tables, name, key, phase)


def test_failure_preserves_previous_results(tables, monkeypatch):
    train.run(*tables, "knn", "A", "cv")
    paths = list(train.OUT.glob("*/*.csv"))
    before = {p: p.read_bytes() for p in paths}
    scorer = Mock(side_effect=[dict.fromkeys(train.METRICS, 0.5), RuntimeError("score failed")])
    monkeypatch.setattr(train, "metrics", SimpleNamespace(score=scorer))
    with pytest.raises(RuntimeError, match="score failed"):
        train.run(*tables, "knn", "A", "cv")
    assert all(p.read_bytes() == contents for p, contents in before.items())


def test_bad_score_rejected(tables, monkeypatch):
    monkeypatch.setattr(train, "metrics", SimpleNamespace(score=lambda *_: {"accuracy": 1.0}))
    with pytest.raises(ValueError, match="score"):
        train.run(*tables, "knn", "A", "cv")
    assert not train.OUT.exists()
