"""Gerçek eğitime ve proje çıktılarına erişmeyen entegrasyon testleri."""

import json
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src import data, main

RUNS = "set,model,fold,accuracy,precision_macro,recall_macro,f1_macro,recall_2,fit_s"
PREDS = "cycle_id,set,model,fold,y_true,y_pred"
CHOICE = dict(set="A", model="rf", params={}, f1_macro_mean=.5, recall_2_mean=.4)


def signal(raw: Path, key: str) -> pd.DataFrame:
    """Döngüye bağlı, ters sıralı yapay sinyal özellikleri verir."""
    assert raw == Path("data/raw")
    ids = np.arange(2205)[::-1]
    values = {"cycle_id": ids}
    for ch in (["PS1", "PS2", "EPS1", "FS1"] if key == "C" else data.CHANNELS):
        stats = ["mean", "std", "min", "max"]
        if key != "A" and data.CHANNELS[ch] == 100:
            stats += ["rms", "dominant_hz", "entropy"]
        for stat in stats:
            values[f"{ch}_{stat}"] = ids * 0.5
    return pd.DataFrame(values)


def physical(raw: Path, key: str) -> pd.DataFrame:
    """Fiziksel özelliklerin anahtar eşleşmesini sınamak için farklı sıra kullanır."""
    df = pd.DataFrame({"cycle_id": np.arange(2205)})
    if key != "A":
        for col in main.PHYSICAL:
            df[col] = df.cycle_id + 1
    return df


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Her test için geçici çalışma alanı ve ekip modülleri kurar."""
    monkeypatch.chdir(tmp_path)
    main.OUT.mkdir()
    ids = np.arange(2205)
    splits = pd.DataFrame(dict(cycle_id=ids, y=ids % 3, group=ids // 3, fold=ids // 3 % 6 - 1))
    monkeypatch.setattr(data, "prepare", Mock(return_value=splits))
    for name in ("features", "physics", "train"):
        monkeypatch.setitem(sys.modules, f"src.{name}", ModuleType(f"src.{name}"))
    monkeypatch.setitem(sys.modules, "src.energy", None)
    features = sys.modules["src.features"]
    features.signal = signal
    features.combine = lambda a, b, k: a.merge(b, on="cycle_id").iloc[::-1]
    sys.modules["src.physics"].physical = physical
    train = sys.modules["src.train"]
    train.run = Mock()
    train.select = Mock(side_effect=lambda: (main.OUT / "selection.json").write_text(
        json.dumps(CHOICE), encoding="utf-8"))
    train.summarize = Mock()
    return train


def test_import_and_help(env: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """Yardım için veri veya ekip modülü yüklenmemelidir."""
    import importlib

    monkeypatch.setitem(sys.modules, "src.features", None)
    importlib.reload(main)
    monkeypatch.setattr(sys, "argv", ["main", "--help"])
    with pytest.raises(SystemExit) as error:
        main.main()
    assert error.value.code == 0 and "cv,test,energy" in capsys.readouterr().out
    data.prepare.assert_not_called()


@pytest.mark.parametrize("args", [[], ["--phase", "train"]])
def test_invalid_cli(env: ModuleType, monkeypatch: pytest.MonkeyPatch, args: list) -> None:
    """Eksik ve geçersiz aşamaları reddeder."""
    monkeypatch.setattr(sys, "argv", ["main", *args])
    with pytest.raises(SystemExit) as error:
        main.main()
    assert error.value.code == 2


def test_missing(env: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """Modül eksikliği ile dolaylı bağımlılık hatasını ayırır."""
    monkeypatch.setitem(sys.modules, "src.features", None)
    with pytest.raises(RuntimeError, match=r"cv.*src.features"):
        main.experiment("cv")
    exc = ModuleNotFoundError("dependency", name="dependency")
    monkeypatch.setattr(main, "import_module", Mock(side_effect=exc))
    with pytest.raises(ModuleNotFoundError, match="dependency"):
        main.experiment("energy")


def test_cv_and_test(env: ModuleType) -> None:
    """Enerji modülü olmadan çağrı sırası, tablolar ve tekrar kilidini sınar."""
    for phase in ("cv", "test"):
        env.run.reset_mock()
        main.experiment(phase)
        calls = [call.args[2:] for call in env.run.call_args_list]
        assert calls == [(m, k, phase) for k in "ABC" for m in ("rf", "knn", "svm", "mlp")]
        env.select.assert_called_once_with()
        assert env.summarize.call_count == int(phase == "test")
    for key, width in zip("ABC", (69, 94, 30)):
        table = pd.read_csv(main.OUT / f"features_{key}.csv")
        assert table.shape == (2205, width)
        np.testing.assert_array_equal(table.cycle_id, np.arange(2205))
        if key != "A":
            np.testing.assert_array_equal(table.FS1__volume_l, table.cycle_id + 1)
    with pytest.raises(RuntimeError, match="Tekrar"):
        main.experiment("test")
    assert env.run.call_count == 12


@pytest.mark.parametrize("case", ["width", "duplicate", "missing", "nan", "inf",
                                  "y", "group", "fold", "text", "columns"])
def test_invalid_features(case: str) -> None:
    """Hatalı tablo sözleşmelerini ayrı girdilerle denetler."""
    df = pd.DataFrame(dict(cycle_id=np.arange(2205), x=np.ones(2205)))
    if case == "width":
        df["extra"] = 1
    elif case in ("duplicate", "missing"):
        df.loc[0, "cycle_id"] = 1 if case == "duplicate" else 2205
    elif case in ("nan", "inf"):
        df.loc[0, "x"] = float(case)
    elif case == "text":
        df["x"] = "abc"
    else:
        df.columns = ["cycle_id", "cycle_id" if case == "columns" else case]
    with pytest.raises(ValueError):
        main.feature_table(df, 1, "test")


@pytest.mark.parametrize("case", ["column", "value"])
def test_shared_features(env: ModuleType, case: str) -> None:
    """C tablosu B ile uyuşmazsa önceki dosyalar korunur."""
    def changed(raw: Path, key: str) -> pd.DataFrame:
        """Yalnızca C setinde ortak sütunu veya değerini değiştirir."""
        df = signal(raw, key)
        if key == "C":
            if case == "column":
                df = df.rename(columns={"PS1_mean": "PS1__mean"})
            else:
                df.loc[0, "PS1_mean"] += 1
        return df

    sys.modules["src.features"].signal = changed
    old = main.OUT / "features_A.csv"
    old.write_text("old")
    with pytest.raises(ValueError, match="B/C"):
        main.experiment("cv")
    assert old.read_text() == "old"
    env.run.assert_not_called()


def test_failed_run(env: ModuleType) -> None:
    """Hatalı deneyde seçimin çağrılmadığını doğrular."""
    env.run.side_effect = [None, ValueError("hata")]
    with pytest.raises(RuntimeError, match="set=A, model=knn"):
        main.experiment("cv")
    env.select.assert_not_called()


@pytest.mark.parametrize("content", [None, "{", "{}", json.dumps(dict(CHOICE, model="bad")),
                                     json.dumps(dict(CHOICE, recall_2_mean=float("inf")))])
def test_selection(env: ModuleType, content: str | None) -> None:
    """Eksik veya bozuk seçimle bağımsız testi başlatmaz."""
    if content is not None:
        (main.OUT / "selection.json").write_text(content)
    with pytest.raises(ValueError, match="selection.json"):
        main.experiment("test")
    env.run.assert_not_called()
    data.prepare.assert_not_called()


def test_stale_selection(env: ModuleType) -> None:
    """Önceki seçimin yeni CV sonucu olarak kabul edilmesini önler."""
    old = main.OUT / "selection.json"
    old.write_text(json.dumps(CHOICE))
    env.select.side_effect = None
    with pytest.raises(ValueError, match="selection.json"):
        main.experiment("cv")
    assert json.loads(old.read_text()) == CHOICE and not main.RECORD.exists()


def test_changed_schema(env: ModuleType) -> None:
    """Geçerli ama CV ile farklı sütun sırası bağımsız testi durdurur."""
    main.experiment("cv")
    record = main.read_json(main.RECORD)
    record["columns"]["A"].reverse()
    main.RECORD.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="sütunları"):
        main.experiment("test")
    assert env.run.call_count == 12


@pytest.mark.parametrize("target", ["A", "B", "C"])
def test_changed_value(env: ModuleType, target: str) -> None:
    """Tek hücre değişikliğini eğitimden ve dosya yayımından önce yakalar."""
    main.experiment("cv")
    before = {p: p.read_bytes() for p in main.OUT.glob("features_*.csv")}
    hashes = main.read_json(main.RECORD)["feature_sha256"]
    assert set(hashes) == set("ABC") and all(len(h) == 64 for h in hashes.values())

    def changed(raw: Path, key: str) -> pd.DataFrame:
        """Tolerans içinde kalan tek bir fark üretir."""
        df = signal(raw, key)
        if key == target:
            df.loc[0, "PS1_mean"] += 1e-10
        return df

    sys.modules["src.features"].signal = changed
    env.run.reset_mock()
    with pytest.raises(ValueError, match=f"{target} setinde.*değerleri"):
        main.experiment("test")
    env.run.assert_not_called()
    assert not main.LOCK.exists()
    assert all(p.read_bytes() == content for p, content in before.items())


def test_stable_digest() -> None:
    """Satır, sütun, işaretli sıfır ve eşdeğer sayı türleri özeti değiştirmez."""
    df = pd.DataFrame({"cycle_id": [1, 0], "x": [2, 0], "z": [0.5, 1.25]})
    other = df.iloc[::-1, ::-1].astype(float)
    other.loc[1, "x"] = -0.0
    assert main.feature_digest(df) == main.feature_digest(other)


def test_interrupted_test(env: ModuleType) -> None:
    """Yarım kalan bağımsız test yeniden eğitim başlatamaz."""
    main.experiment("cv")
    env.run.reset_mock()
    env.run.side_effect = [None, ValueError("kesinti")]
    with pytest.raises(RuntimeError, match="kesinti"):
        main.experiment("test")
    assert main.read_json(main.LOCK)["status"] == "started"
    with pytest.raises(RuntimeError, match="Tekrar"):
        main.experiment("test")
    assert env.run.call_count == 2
    env.summarize.assert_not_called()


def test_group_leak(env: ModuleType) -> None:
    """Bir grubun test ve geliştirmeye yayılmasını önler."""
    data.prepare.return_value.loc[0, "fold"] = 0
    with pytest.raises(ValueError, match="grup"):
        main.experiment("cv")


def test_changed_splits(env: ModuleType) -> None:
    """Yeni bölmeler eski dosyanın üzerine yazılamaz."""
    main.experiment("cv")
    path = main.OUT / "splits.csv"
    before = path.read_bytes()
    data.prepare.return_value.loc[:2, "fold"] = 1
    with pytest.raises(ValueError, match="bölmeleri"):
        main.experiment("test")
    assert before == path.read_bytes() and env.run.call_count == 12


def test_energy(env: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """Enerji aşamasının özellik ve eğitim gerektirmediğini doğrular."""
    energy = ModuleType("src.energy")
    energy.benchmark = Mock()
    monkeypatch.setitem(sys.modules, "src.energy", energy)
    monkeypatch.setitem(sys.modules, "src.features", None)
    path = main.OUT / "energy.csv"
    path.write_text("old")
    main.experiment("energy")
    energy.benchmark.assert_called_once()
    raw, splits = energy.benchmark.call_args.args
    assert raw == main.RAW and path.read_text() == "old"
    pd.testing.assert_frame_equal(splits, data.prepare.return_value)
    env.run.assert_not_called()


def test_end_to_end(env: ModuleType) -> None:
    """Yapay doğrulama tahminlerini ve iki sonuç dosyasının şemasını sınar."""
    rows, predictions = [], []

    def run(features: pd.DataFrame, splits: pd.DataFrame, name: str, key: str, phase: str) -> None:
        """Gerçek eğitim yapmadan kat bazlı örnek çıktılar oluşturur."""
        joined = splits.merge(features, on="cycle_id", validate="one_to_one")
        for k in range(5):
            train = joined[(joined.fold >= 0) & (joined.fold != k)]
            val = joined[joined.fold == k]
            assert set(train.group).isdisjoint(val.group)
            assert set(joined[joined.fold == -1].group).isdisjoint(set(train.group) | set(val.group))
            pred = (val.PS1_mean * 2).astype(int) % 2
            predictions.append(pd.DataFrame(dict(cycle_id=val.cycle_id, set=key, model=name,
                                                 fold=k, y_true=val.y, y_pred=pred)))
            rows.append(dict(set=key, model=name, fold=k, accuracy=(pred == val.y).mean(),
                             precision_macro=0, recall_macro=0, f1_macro=0, recall_2=0, fit_s=0))

    env.run.side_effect = run
    main.experiment("cv")
    pd.DataFrame(rows).to_csv(main.OUT / "runs.csv", index=False)
    pd.concat(predictions).to_csv(main.OUT / "predictions.csv", index=False)
    runs = pd.read_csv(main.OUT / "runs.csv")
    preds = pd.read_csv(main.OUT / "predictions.csv")
    assert list(runs) == RUNS.split(",") and len(runs) == 60
    assert list(preds) == PREDS.split(",")
    assert not preds.duplicated(["set", "model", "cycle_id"]).any()
    splits = data.prepare.return_value
    assert set(preds.cycle_id) == set(splits[splits.fold >= 0].cycle_id)


def test_windows_splits(env: ModuleType) -> None:
    """CRLF kabul edilir, tek bir etiket değişikliği durdurulur."""
    main.experiment("cv")
    path = main.OUT / "splits.csv"
    windows = path.read_bytes().replace(b"\n", b"\r\n")
    path.write_bytes(windows.replace(b"0,0,0,-1", b"0,1,0,-1", 1))
    with pytest.raises(ValueError, match="bölmeleri"):
        main.experiment("test")
    assert not main.LOCK.exists()
    path.write_bytes(windows)
    main.experiment("test")
    env.summarize.assert_called_once()


def test_cycle_binding() -> None:
    """Aynı değerler başka döngülere bağlandığında özet değişir."""
    df = pd.DataFrame({"cycle_id": [0, 1], "x": [3, 4]})
    assert main.feature_digest(df) != main.feature_digest(df.assign(cycle_id=[1, 0]))


def test_missing_fold_class(env: ModuleType) -> None:
    """Genel dağılım geçerli olsa bile tek sınıfı eksik bir kat reddedilir."""
    df = data.prepare.return_value
    df.loc[df.fold == 1, "y"] = 0
    with pytest.raises(ValueError, match="üç sınıf"):
        main.experiment("cv")


def test_cv_interrupted(env: ModuleType) -> None:
    """İşlem kesintisi sonrasında kısmi CV tekrar kullanılamaz."""
    env.run.side_effect = [None, KeyboardInterrupt()]
    with pytest.raises(KeyboardInterrupt):
        main.experiment("cv")
    for phase in ("cv", "test"):
        with pytest.raises(RuntimeError, match="Yarım"):
            main.experiment(phase)
    assert main.CV_PENDING.exists() and not main.RECORD.exists()
    env.select.assert_not_called()


def test_stale_runs(env: ModuleType) -> None:
    """Eski deneyler yeni CV'ye veya onaylanmış CV sonrasına eklenemez."""
    old = main.OUT / "runs" / "old.csv"
    old.parent.mkdir()
    old.write_text("old")
    with pytest.raises(ValueError, match="Önceki"):
        main.experiment("cv")
    assert old.read_text() == "old"
    old.rename(main.OUT / "archived.csv")
    main.experiment("cv")
    old.write_text("extra")
    with pytest.raises(ValueError, match="sonuç dosyaları"):
        main.experiment("test")
    assert not main.LOCK.exists()


def test_cv_after_test(env: ModuleType) -> None:
    """Önceki sözleşme ve tamamlanan test yanlışlıkla geçersiz kılınamaz."""
    main.experiment("cv")
    saved = main.RECORD.read_bytes()
    with pytest.raises(ValueError, match="Önceki"):
        main.experiment("cv")
    main.experiment("test")
    with pytest.raises(RuntimeError, match="Tekrar"):
        main.experiment("cv")
    assert main.RECORD.read_bytes() == saved
    assert main.read_json(main.LOCK)["status"] == "completed"
    assert env.run.call_count == 24


def test_delivery(env: ModuleType) -> None:
    """Geçici ekip çıktılarında iki aşamanın teslim sayılarını ve anahtarlarını denetler."""
    out = main.OUT
    pairs = [(s, m) for s in "ABC" for m in ("rf", "knn", "svm", "mlp")]
    for folder in ("runs", "predictions"):
        (out / folder).mkdir()

    def run(features, splits, name, key, phase):
        """Yalnız şema sınaması için dosya üretir."""
        folds = list(range(5)) if phase == "cv" else [-1]
        part = splits[splits.fold.isin(folds)]
        filename = f"{phase}_{key}_{name}.csv"
        rows = [[key, name, k, 0, 0, 0, 0, 0, 0] for k in folds]
        pd.DataFrame(rows, columns=RUNS.split(",")).to_csv(out / "runs" / filename, index=False)
        pred = pd.DataFrame(dict(cycle_id=part.cycle_id, set=key, model=name,
                                 fold=part.fold, y_true=part.y, y_pred=0))
        pred.to_csv(out / "predictions" / filename, index=False)

    def summary(phase):
        """Kesinleşmiş satır sayıları için temsili çıktılar yazar."""
        pd.DataFrame(pairs, columns=["set", "model"]).to_csv(out / f"{phase}_summary.csv", index=False)
        if phase == "cv":
            (out / "selection.json").write_text(json.dumps(CHOICE))
        else:
            pd.DataFrame({"fixture_id": range(16)}).to_csv(out / "set_deltas.csv", index=False)

    env.run.side_effect = run
    env.select.side_effect = lambda: summary("cv")
    env.summarize.side_effect = lambda: summary("test")
    for phase in ("cv", "test"):
        main.experiment(phase)
        splits = pd.read_csv(out / "splits.csv")
        assert list(splits) == ["cycle_id", "y", "group", "fold"]
        expected = splits[splits.fold >= 0] if phase == "cv" else splits[splits.fold == -1]
        summary_df = pd.read_csv(out / f"{phase}_summary.csv")
        assert sorted(summary_df.itertuples(index=False, name=None)) == sorted(pairs)
        for folder, header in (("runs", RUNS), ("predictions", PREDS)):
            files = list((out / folder).glob(f"{phase}_*.csv"))
            assert len(files) == 12
            found = set()
            for path in files:
                df = pd.read_csv(path)
                assert list(df) == header.split(",")
                assert df[["set", "model"]].drop_duplicates().shape[0] == 1
                found.add((df.set.iloc[0], df.model.iloc[0]))
                if folder == "runs":
                    assert sorted(df.fold) == sorted(expected.fold.unique())
                else:
                    np.testing.assert_array_equal(df[["cycle_id", "fold", "y_true"]].values,
                                                  expected[["cycle_id", "fold", "y"]].values)
            assert found == set(pairs)
    assert len(pd.read_csv(out / "set_deltas.csv")) == 16
