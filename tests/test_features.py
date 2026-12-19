
"""HydroSense - Özellik çıkarma birim testleri.

Sorumlu: Kişi 02 - Elif Nur Aydın
PRD sürümü: 1.2
"""

import numpy as np
import pandas as pd
import pytest

from src import features


# 1. İstatistiksel özellik testi

def test_statistical_features():
    values = np.array([[1.0, 2.0, 3.0, 4.0]])

    result = features._statistical_features(values)

    assert result["mean"][0] == pytest.approx(2.5)
    assert result["std"][0] == pytest.approx(np.sqrt(1.25))
    assert result["min"][0] == 1.0
    assert result["max"][0] == 4.0


# 2. 5 Hz sinüs sinyali testi

def test_sine_wave():
    t = np.arange(6000) / 100.0

    values = np.sin(2 * np.pi * 5 * t).reshape(1, -1)

    result = features._spectral_features(values)

    assert result["dominant_hz"][0] == pytest.approx(
        5.0, abs=100 / 6000
    )

    assert result["rms"][0] == pytest.approx(
        1 / np.sqrt(2), abs=1e-6
    )

    assert 0 <= result["entropy"][0] <= 1


# 3. Sabit sinyal testi

def test_constant_signal():
    values = np.full((1, 6000), 3.0)

    stats = features._statistical_features(values)
    spectral = features._spectral_features(values)

    assert stats["mean"][0] == 3.0
    assert stats["std"][0] == 0.0
    assert spectral["rms"][0] == 3.0
    assert spectral["dominant_hz"][0] == 0.0
    assert spectral["entropy"][0] == 0.0


# 4. Test verisi oluşturma

@pytest.fixture
def raw_data(tmp_path, monkeypatch):
    monkeypatch.setattr(features, "N_CYCLES", 2)

    for index, channel in enumerate(features.CHANNELS):
        rate = features.SAMPLE_RATES[channel]
        t = np.arange(rate * 60) / rate

        values = np.vstack([
            index + np.sin(2 * np.pi * 0.2 * t),
            index + np.cos(2 * np.pi * 0.3 * t),
        ])

        np.savetxt(
            tmp_path / f"{channel}.txt",
            values,
            delimiter="\t",
        )

    return tmp_path


# 5. Set boyutları ve sütun sıralaması

@pytest.mark.parametrize(
    "set_id, expected_count",
    [
        ("A", 68),
        ("B", 89),
        ("C", 25),
    ],
)
def test_signal_sets(raw_data, set_id, expected_count):
    result = features.signal(raw_data, set_id)

    assert result.shape == (2, expected_count + 1)
    assert result["cycle_id"].tolist() == [0, 1]

    channels = (
        ["PS1", "PS2", "EPS1", "FS1"]
        if set_id == "C"
        else [
            "PS1", "PS2", "PS3", "PS4", "PS5", "PS6",
            "EPS1", "FS1", "FS2", "TS1", "TS2",
            "TS3", "TS4", "VS1", "CE", "CP", "SE",
        ]
    )

    expected_columns = ["cycle_id"]

    for channel in channels:
        names = ["mean", "std", "min", "max"]

        if set_id in ("B", "C") and channel in [
            "PS1", "PS2", "PS3", "PS4",
            "PS5", "PS6", "EPS1",
        ]:
            names += ["rms", "dominant_hz", "entropy"]

        expected_columns.extend(
            f"{channel}__{name}" for name in names
        )

    assert list(result.columns) == expected_columns
    assert np.isfinite(result.to_numpy()).all()


# 6. Set C yalnızca dört sensör kullanmalı

def test_set_c_only_required_channels(raw_data):
    for channel in features.CHANNELS:
        if channel not in features.REDUCED_CHANNELS:
            (raw_data / f"{channel}.txt").unlink()

    result = features.signal(raw_data, "C")

    assert result.shape == (2, 26)


# 7. Set A, B ve C ortak özelliklerinin eşitliği

def test_common_features_equal(raw_data):
    a = features.signal(raw_data, "A")
    b = features.signal(raw_data, "B")
    c = features.signal(raw_data, "C")

    pd.testing.assert_frame_equal(
        a, b[a.columns]
    )

    pd.testing.assert_frame_equal(
        c, b[c.columns]
    )


# 8. Geçici fiziksel özellik tablosu

def make_physical_table(set_id):
    data = {"cycle_id": [1, 0]}

    if set_id in ("B", "C"):
        data.update({
            "EPS1__energy_wh": [10.0, 20.0],
            "FS1__volume_l": [5.0, 6.0],
            "PS1__delta_bar": [0.1, 0.2],
            "FS1__delta_lpm": [0.3, 0.4],
        })

    return pd.DataFrame(data)


# 9. Birleştirilmiş set boyutları

@pytest.mark.parametrize(
    "set_id, expected_count",
    [
        ("A", 68),
        ("B", 93),
        ("C", 29),
    ],
)
def test_combine_sets(raw_data, set_id, expected_count):
    signal_df = features.signal(raw_data, set_id)
    physical_df = make_physical_table(set_id)

    result = features.combine(
        signal_df, physical_df, set_id
    )

    assert result.shape == (2, expected_count + 1)
    assert result["cycle_id"].tolist() == [0, 1]

    assert list(result.columns) == (
        list(signal_df.columns)
        + list(physical_df.columns[1:])
    )

    assert np.isfinite(result.to_numpy()).all()

    if set_id in ("B", "C"):
        assert result["EPS1__energy_wh"].tolist() == [
            20.0, 10.0
        ]


# 10. Tekrarlanan cycle_id kontrolü

def test_duplicate_cycle_id(raw_data):
    signal_df = features.signal(raw_data, "B")
    physical_df = make_physical_table("B")

    physical_df["cycle_id"] = [0, 0]

    with pytest.raises(ValueError):
        features.combine(signal_df, physical_df, "B")


# 11. Eşleşmeyen cycle_id kontrolü

def test_mismatched_cycle_id(raw_data):
    signal_df = features.signal(raw_data, "B")
    physical_df = make_physical_table("B")

    physical_df["cycle_id"] = [0, 2]

    with pytest.raises(ValueError):
        features.combine(signal_df, physical_df, "B")


# 12. NaN ve sonsuz değer kontrolü

@pytest.mark.parametrize("invalid_value", [np.nan, np.inf])
def test_invalid_values(raw_data, invalid_value):
    signal_df = features.signal(raw_data, "B")
    physical_df = make_physical_table("B")

    physical_df.loc[0, "EPS1__energy_wh"] = invalid_value

    with pytest.raises(ValueError):
        features.combine(signal_df, physical_df, "B")


# 13. Hatalı dosya boyutu kontrolü

def test_invalid_shape(raw_data):
    np.savetxt(
        raw_data / "PS1.txt",
        np.ones((2, 10)),
        delimiter="\t",
    )

    with pytest.raises(ValueError):
        features.signal(raw_data, "A")


# 14. Eksik sensör dosyası kontrolü

def test_missing_channel(raw_data):
    (raw_data / "PS1.txt").unlink()

    with pytest.raises(FileNotFoundError):
        features.signal(raw_data, "A")


# 15. Geçersiz set kontrolü

def test_invalid_set(raw_data):
    with pytest.raises(ValueError):
        features.signal(raw_data, "D")
