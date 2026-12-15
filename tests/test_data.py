"""Yapay döngülerle veri sözleşmesi kontrolleri."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from src import data


@pytest.fixture
def raw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Geçici dizinde tek kanallı bir deney kurar."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data, "CHANNELS", {"TS1": 1})
    folder = tmp_path / "raw"
    folder.mkdir()
    profile = np.zeros((2205, 5))
    profile[:, 2] = np.arange(2205) // 5 % 3
    np.savetxt(folder / "profile.txt", profile, delimiter="\t", fmt="%d")
    np.savetxt(folder / "TS1.txt", np.ones((2205, 60)), delimiter="\t", fmt="%d")
    return folder


def test_profile(raw: Path) -> None:
    """Profil boyutunu ve hedef sütununu doğrular."""
    a = data.read_profile(raw)
    assert a.shape == (2205, 5)
    np.testing.assert_array_equal(a[:, 2], np.arange(2205) // 5 % 3)


@pytest.mark.parametrize("shape", [(2204, 5), (2205, 6)])
def test_shape(raw: Path, shape: tuple[int, int]) -> None:
    """Profilde yanlış boyutu reddeder."""
    np.savetxt(raw / "profile.txt", np.zeros(shape), delimiter="\t")
    with pytest.raises(ValueError, match="boyut"):
        data.read_profile(raw)


@pytest.mark.parametrize("value,error", [(3, "etiket"), (1.5, "etiket"),
                                         (np.nan, "eksik=1"), (np.inf, "sonsuz=1")])
def test_invalid(raw: Path, value: float, error: str) -> None:
    """Geçersiz değerlerin tamsayıya dönüşmesini engeller."""
    a = data.read_profile(raw)
    a[0, 2] = value
    np.savetxt(raw / "profile.txt", a, delimiter="\t")
    with pytest.raises(ValueError, match=error):
        data.prepare(raw)
    assert not data.OUT.exists()


@pytest.mark.parametrize("column", range(5))
def test_groups(column: int) -> None:
    """AAA-BB-AA dizisinde yalnızca bileşen değişimleri grup başlatır."""
    a = np.zeros((7, 5))
    a[3:5, column] = 1
    expected = [0] * 7 if column == 4 else [0, 0, 0, 1, 1, 2, 2]
    np.testing.assert_array_equal(data.consecutive_groups(a), expected)


def test_contract(raw: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CSV, sıra, tekrarlanabilirlik ve kalite raporu kullanımını doğrular."""
    df = data.prepare(raw)
    assert df.columns.tolist() == ["cycle_id", "y", "group", "fold"]
    assert df.cycle_id.is_unique
    np.testing.assert_array_equal(df.cycle_id, np.arange(2205))
    np.testing.assert_array_equal(df.y, data.read_profile(raw)[:, 2])
    pd.testing.assert_frame_equal(df, pd.read_csv("artifacts/splits.csv"))
    monkeypatch.setattr(data, "analyze_sensors", lambda _: pytest.fail("Tekrar okundu"))
    pd.testing.assert_frame_equal(df, data.prepare(raw))


def test_partitions(raw: Path) -> None:
    """İç ve dış grupları, sınıfları ve doğrulama kapsamını sınar."""
    df = data.prepare(raw)
    test = df[df.fold == -1]
    dev = df[df.fold >= 0]
    assert set(test.y) == set(dev.y) == {0, 1, 2}
    assert set(test.group).isdisjoint(dev.group)
    seen = []
    for k in range(5):
        train, val = dev[dev.fold != k], dev[dev.fold == k]
        assert set(train.y) == set(val.y) == {0, 1, 2}
        assert set(train.group).isdisjoint(val.group)
        assert set(train.group).isdisjoint(test.group)
        assert set(val.group).isdisjoint(test.group)
        seen.extend(val.cycle_id)
    assert sorted(seen) == dev.cycle_id.tolist()
    assert len(dev) + len(test) == 2205


@pytest.mark.parametrize("k", range(5))
def test_indices(raw: Path, k: int) -> None:
    """İç katları bağımsız üreterek mutlak döngü indeksleriyle karşılaştırır."""
    df = data.prepare(raw)
    meta = json.loads(Path("artifacts/split_metadata.json").read_text(encoding="utf-8"))
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=meta["random_state"])
    dev, test = list(cv.split(df, df.y, df.group))[meta["outer_fold"]]
    part = df.iloc[dev]
    train, val = list(cv.split(part, part.y, part.group))[k]
    np.testing.assert_array_equal(test, df.index[df.fold == -1])
    np.testing.assert_array_equal(dev[val], df.index[df.fold == k])
    np.testing.assert_array_equal(dev[train], df.index[(df.fold >= 0) & (df.fold != k)])


def test_missing_sensor(raw: Path) -> None:
    """Eksik kanalın hata mesajında bulunmasını ister."""
    (raw / "TS1.txt").unlink()
    with pytest.raises(FileNotFoundError, match="TS1.txt"):
        data.prepare(raw)


@pytest.mark.parametrize("value,error", [(None, "boyut"), (np.nan, "eksik=1"),
                                         (-np.inf, "sonsuz=1")])
def test_sensor(raw: Path, value: float | None, error: str) -> None:
    """Bozuk kanalın sonuç üretmesini engeller."""
    a = np.zeros((2205, 59 if value is None else 60))
    if value is not None:
        a[0, 0] = value
    np.savetxt(raw / "TS1.txt", a, delimiter="\t")
    with pytest.raises(ValueError, match=error):
        data.prepare(raw)
    assert not data.OUT.exists()


def test_iqr() -> None:
    """Sınır dışı ölçümün sayıldığını ve korunduğunu denetler."""
    a = np.array([[0, 1, 2, 3, 100]])
    original = a.copy()
    stats = data.quality_stats(a)
    assert (stats["lower"], stats["upper"]) == (-2, 6)
    assert stats["outside_count"] == 1 and stats["outside_pct"] == 20
    np.testing.assert_array_equal(a, original)
