"""Işıl'ın modelleri, anahtar eşleştirmesi ve sızıntı kontrolleri."""

import json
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


@pytest.fixture
def cv_files(tmp_path, monkeypatch):
    """Eğitim yapmadan, bilinen metriklere sahip 12 CV dosyası kurar."""
    monkeypatch.chdir(tmp_path)
    folder = train.OUT / "runs"
    folder.mkdir(parents=True)
    for set_id in train.SETS:
        for name in train.MODELS:
            rows = [dict(set=set_id, model=name, fold=k,
                         **{metric: 0.1 * (k + 1) for metric in train.METRICS}, fit_s=k + 1)
                    for k in range(5)]
            pd.DataFrame(rows, columns=train.RUN_COLUMNS).to_csv(
                folder / f"{set_id}_{name}_cv.csv", index=False)
    return folder


def test_selection_summary_and_all_fixed_settings(cv_files):
    train.select()
    summary = pd.read_csv(train.OUT / "cv_summary.csv")
    assert len(summary) == 12 and not summary.duplicated(["set", "model"]).any()
    assert list(summary) == ["set", "model", *[
        f"{metric}_{suffix}" for metric in (*train.METRICS, "fit_s") for suffix in ("mean", "std")]]
    for metric in train.METRICS:
        np.testing.assert_allclose(summary[f"{metric}_mean"], 0.3)
        np.testing.assert_allclose(summary[f"{metric}_std"], np.std([.1, .2, .3, .4, .5], ddof=1))
    np.testing.assert_allclose(summary.fit_s_mean, 3)
    np.testing.assert_allclose(summary.fit_s_std, np.std([1, 2, 3, 4, 5], ddof=1))
    selected = json.loads((train.OUT / "selection.json").read_text())
    assert set(selected) == {"set", "model", "f1_macro_mean", "recall_2_mean", "params"}
    assert (selected["set"], selected["model"]) == ("C", "knn")
    configs = selected["params"]["configurations"]
    assert set(configs) == {f"{s}_{m}" for s in train.SETS for m in train.MODELS}
    assert configs["A_rf"]["params"]["n_estimators"] == 150
    assert configs["B_rf"]["params"]["random_state"] == 42
    assert configs["C_knn"]["params"]["steps"][1][1]["params"]["n_neighbors"] == 5
    assert configs["B_svm"]["params"]["steps"][1][1]["params"]["C"] == 1
    assert configs["B_mlp"]["params"]["steps"][1][1]["params"]["hidden_layer_sizes"] == [64, 32]


@pytest.mark.parametrize("case,expected", [
    ("f1", ("A", "rf")), ("recall", ("B", "svm")),
    ("channels", ("C", "knn")), ("set_name", ("A", "knn")),
    ("model_name", ("C", "knn")), ("precision", ("B", "rf")),
])
def test_selection_order_without_rounding(cv_files, case, expected):
    for path in cv_files.glob("*_cv.csv"):
        df = pd.read_csv(path)
        df[list(train.METRICS)] = 0.5
        if case == "f1" and path.stem == "A_rf_cv":
            df["f1_macro"] = 0.6
        elif case == "recall" and path.stem == "B_svm_cv":
            df["recall_2"] = 0.6
        elif case == "set_name" and not path.stem.startswith("C_"):
            df["f1_macro"] = 0.6
        elif case == "precision" and path.stem == "B_rf_cv":
            df["f1_macro"] = 0.50000000000001
        df.to_csv(path, index=False)
    # Test puanları seçimde okunmamalı.
    (cv_files / "A_rf_test.csv").write_text("invalid test results")
    train.select()
    selected = json.loads((train.OUT / "selection.json").read_text())
    assert (selected["set"], selected["model"]) == expected
    if case == "precision":
        assert selected["f1_macro_mean"] > 0.5


@pytest.mark.parametrize("case", ["missing", "duplicate_fold", "test_fold", "fractional_fold",
                                  "missing_fold", "extra_fold", "model", "set", "schema",
                                  "nan", "inf", "negative_fit", "out_of_range", "text"])
def test_incomplete_cv_preserves_previous_selection(cv_files, case):
    path = cv_files / "C_mlp_cv.csv"
    df = pd.read_csv(path)
    if case == "missing":
        path.unlink()
    elif case == "duplicate_fold":
        df.loc[0, "fold"] = 1
    elif case == "test_fold":
        df.loc[0, "fold"] = -1
    elif case == "fractional_fold":
        df["fold"] = df.fold.astype(float) + 0.5
    elif case == "missing_fold":
        df = df.iloc[:-1]
    elif case == "extra_fold":
        df = pd.concat([df, df.iloc[:1]])
    elif case == "model":
        df["model"] = "rf"
    elif case == "set":
        df["set"] = "A"
    elif case == "schema":
        df = df.drop(columns="accuracy")
    elif case in ("nan", "inf"):
        df.loc[0, "recall_2"] = float(case)
    elif case == "negative_fit":
        df.loc[0, "fit_s"] = -1
    elif case == "out_of_range":
        df.loc[0, "f1_macro"] = 1.01
    elif case == "text":
        df["fit_s"] = "bad"
    if case != "missing":
        df.to_csv(path, index=False)
    paths = [train.OUT / "cv_summary.csv", train.OUT / "selection.json"]
    for output in paths:
        output.write_text("previous version")
    with pytest.raises(ValueError, match="C_mlp_cv.csv"):
        train.select()
    assert all(output.read_text() == "previous version" for output in paths)


def test_select_without_artifacts_fails_cleanly(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="A_rf_cv.csv"):
        train.select()
    assert not train.OUT.exists()


def test_select_is_repeatable_and_matches_main_contract(cv_files):
    from src import main

    train.select()
    first = (train.OUT / "selection.json").read_bytes()
    digest = main.selection()
    train.select()
    assert (train.OUT / "selection.json").read_bytes() == first
    assert main.selection() == digest


@pytest.fixture
def complete_results(cv_files):
    """CV ve testte farklı, elle hesaplanabilen set puanları sağlar."""
    for path in cv_files.glob("*_cv.csv"):
        df = pd.read_csv(path)
        df[list(train.METRICS)] = {"A": .6, "B": .8, "C": .79}[df["set"].iloc[0]]
        df.to_csv(path, index=False)
    train.select()
    for set_id in train.SETS:
        for name in train.MODELS:
            value = {"A": .5, "B": .72, "C": .7}[set_id]
            row = dict(set=set_id, model=name, fold=-1,
                       **dict.fromkeys(train.METRICS, value), fit_s=2.5)
            if set_id == "C" and name == "rf":
                row["recall_2"] = .69
            pd.DataFrame([row], columns=train.RUN_COLUMNS).to_csv(
                cv_files / f"{set_id}_{name}_test.csv", index=False)
    return cv_files


def test_summarize_and_deltas_schema_values_and_boundary(complete_results):
    selected = (train.OUT / "selection.json").read_bytes()
    train.summarize()
    summary = pd.read_csv(train.OUT / "test_summary.csv")
    differences = pd.read_csv(train.OUT / "set_deltas.csv", float_precision="round_trip")
    assert summary.shape == (12, 9) and list(summary) == train.RUN_COLUMNS
    assert not summary.duplicated(["set", "model"]).any() and summary.fold.eq(-1).all()
    assert differences.shape == (16, 6) and list(differences) == train.DELTA_COLUMNS
    assert not differences.duplicated(["phase", "model", "metric"]).any()
    for row in differences.itertuples():
        np.testing.assert_allclose(row.delta_b_a, .2 if row.phase == "cv" else .22)
        fail = row.phase == "test" and row.model == "rf" and row.metric == "recall_2"
        expected = -.01 if row.phase == "cv" else (-.03 if fail else -.02)
        assert row.delta_c_b == expected
        assert row.esik_ok == int(not fail)
    decisions = differences.groupby("model").esik_ok.all()
    assert not decisions["rf"] and decisions.drop("rf").all()
    assert (train.OUT / "selection.json").read_bytes() == selected
    before = {p: p.read_bytes() for p in train.OUT.glob("*_summary.csv")}
    train.summarize()
    assert all(p.read_bytes() == content for p, content in before.items())


def test_summarize_calls_deltas_after_publishing_summary(complete_results, monkeypatch):
    original = train.deltas

    def check():
        assert len(pd.read_csv(train.OUT / "test_summary.csv")) == 12
        original()

    spy = Mock(side_effect=check)
    monkeypatch.setattr(train, "deltas", spy)
    train.summarize()
    spy.assert_called_once_with()


@pytest.mark.parametrize("case", ["missing", "extra", "cv_fold", "model", "set", "nan",
                                  "inf", "negative_fit", "metric", "schema"])
def test_invalid_test_run_preserves_outputs(complete_results, case):
    train.summarize()
    outputs = {p: p.read_bytes() for p in train.OUT.glob("*.csv")}
    path = complete_results / "C_mlp_test.csv"
    df = pd.read_csv(path)
    if case == "missing":
        path.unlink()
    elif case == "extra":
        df = pd.concat([df, df])
    elif case == "cv_fold":
        df["fold"] = 0
    elif case in ("set", "model"):
        df[case] = "wrong"
    elif case in ("nan", "inf"):
        df["accuracy"] = float(case)
    elif case == "negative_fit":
        df["fit_s"] = -1
    elif case == "metric":
        df["f1_macro"] = 1.01
    else:
        df = df.drop(columns="recall_2")
    if case != "missing":
        df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="C_mlp_test.csv"):
        train.summarize()
    assert all(p.read_bytes() == content for p, content in outputs.items())


@pytest.mark.parametrize("phase", ["cv", "test"])
@pytest.mark.parametrize("case", ["missing", "duplicate", "nan", "metric", "negative", "schema"])
def test_invalid_summaries_preserve_deltas(complete_results, phase, case):
    train.summarize()
    output = train.OUT / "set_deltas.csv"
    before = output.read_bytes()
    path = train.OUT / f"{phase}_summary.csv"
    df = pd.read_csv(path)
    if case == "missing":
        path.unlink()
    elif case == "duplicate":
        df.iloc[-1] = df.iloc[0]
    elif case == "nan":
        df.iloc[0, 3] = float("nan")
    elif case == "metric":
        df["f1_macro_mean" if phase == "cv" else "f1_macro"] = 1.1
    elif case == "negative":
        df["fit_s_std" if phase == "cv" else "fit_s"] = -1
    else:
        df = df.drop(columns="model")
    if case != "missing":
        df.to_csv(path, index=False)
    with pytest.raises(ValueError, match=f"{phase}_summary.csv"):
        train.deltas()
    assert output.read_bytes() == before


@pytest.mark.parametrize("previous", [True, False])
def test_summarize_rolls_back_when_deltas_fails(complete_results, monkeypatch, previous):
    paths = [train.OUT / "test_summary.csv", train.OUT / "set_deltas.csv"]
    if previous:
        train.summarize()
    before = {p: p.read_bytes() if p.exists() else None for p in paths}

    def fail():
        paths[1].write_text("interrupted output")
        raise RuntimeError("deltas failed")

    monkeypatch.setattr(train, "deltas", fail)
    with pytest.raises(RuntimeError, match="deltas failed"):
        train.summarize()
    for path, contents in before.items():
        assert (path.read_bytes() if path.exists() else None) == contents


def test_delta_below_threshold_is_not_rounded_up(complete_results):
    train.summarize()
    path = train.OUT / "test_summary.csv"
    df = pd.read_csv(path)
    mask = df["set"].eq("C") & df.model.eq("knn")
    df.loc[mask, "f1_macro"] = .69999999999999
    df.to_csv(path, index=False)
    train.deltas()
    result = pd.read_csv(train.OUT / "set_deltas.csv")
    row = result[(result.phase == "test") & (result.model == "knn") & (result.metric == "f1_macro")]
    assert row.esik_ok.item() == 0 and row.delta_c_b.item() < -.02


def test_full_72_fit_flow_with_synthetic_data(tables, monkeypatch):
    from sklearn.dummy import DummyClassifier

    estimators = []

    def build(_):
        estimator = DummyClassifier(strategy="most_frequent")
        estimators.append(estimator)
        return estimator

    monkeypatch.setattr(train, "classical", SimpleNamespace(build=build))
    for key in train.SETS:
        for name in train.MODELS:
            train.run(*tables, name, key, "cv")
    train.select()
    selection = (train.OUT / "selection.json").read_bytes()
    for key in train.SETS:
        for name in train.MODELS:
            train.run(*tables, name, key, "test")
    train.summarize()
    fitted = [estimator for estimator in estimators if hasattr(estimator, "classes_")]
    assert len(fitted) == len({id(estimator) for estimator in fitted}) == 72
    assert len(pd.read_csv(train.OUT / "cv_summary.csv")) == 12
    assert len(pd.read_csv(train.OUT / "test_summary.csv")) == 12
    assert len(pd.read_csv(train.OUT / "set_deltas.csv")) == 16
    assert (train.OUT / "selection.json").read_bytes() == selection


def test_real_feature_physics_and_four_model_integration(tables, monkeypatch, tmp_path):
    """Gerçek ekip modüllerini yapay ham sinyallerle uçtan uca birleştirir."""
    from src import features, main, physics

    _, splits = tables
    raw = tmp_path / "raw"
    raw.mkdir()
    monkeypatch.setattr(features, "N_CYCLES", len(splits))
    # Yalnız satır sayısı küçültülür; bütün kanallar ve 60 saniyelik ölçümler gerçek şemadadır.
    labels = splits.y.to_numpy()[:, None]
    for index, channel in enumerate(features.CHANNELS):
        rate = features.SAMPLE_RATES[channel]
        t = np.arange(rate * 60) / rate
        values = 20 + index + labels * 10 + np.sin(2 * np.pi * .2 * t)[None, :]
        np.savetxt(raw / f"{channel}.txt", values, delimiter="\t", fmt="%.6f")

    combined = {}
    for key, (_, count) in train.SETS.items():
        signal = features.signal(raw, key)
        physical = physics.physical(raw, key)
        main.signal_schema(list(signal)[1:], key)
        # Ayrı sıralanan girdiler cycle_id üzerinden eşleşmelidir.
        table = features.combine(signal.iloc[::-1], physical, key)
        assert table.shape == (36, count + 1)
        np.testing.assert_array_equal(table.cycle_id, splits.cycle_id)
        if key != "A":
            assert list(table)[-4:] == main.PHYSICAL
        combined[key] = table
    pd.testing.assert_frame_equal(combined["C"], combined["B"][combined["C"].columns])

    for key, table in combined.items():
        for name in train.MODELS:
            train.run(table, splits, name, key, "cv")
    train.select()
    selection = (train.OUT / "selection.json").read_bytes()
    for key, table in combined.items():
        for name in train.MODELS:
            train.run(table, splits, name, key, "test")
    train.summarize()
    assert pd.read_csv(train.OUT / "cv_summary.csv").shape == (12, 14)
    assert pd.read_csv(train.OUT / "test_summary.csv").shape == (12, 9)
    assert pd.read_csv(train.OUT / "set_deltas.csv").shape == (16, 6)
    assert (train.OUT / "selection.json").read_bytes() == selection
    for key in train.SETS:
        for name in train.MODELS:
            for phase, count in (("cv", 30), ("test", 6)):
                df = pd.read_csv(train.OUT / "predictions" / f"{key}_{name}_{phase}.csv")
                assert len(df) == count and df.cycle_id.is_unique
                expected = splits.loc[splits.fold.ge(0) if phase == "cv" else splits.fold.eq(-1)]
                assert set(df.cycle_id) == set(expected.cycle_id)
