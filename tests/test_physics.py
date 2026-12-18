from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest

from src.physics import PHYSICAL_COLUMNS, physical
from src.energy import ENERGY_COLUMNS, ETKB_2023_G_CO2E_PER_KWH, measure


def _write_synthetic_raw(raw_dir: Path, n_cycles: int = 3) -> None:
    # Sabit 600 W ile 60 s sonunda tam 10 Wh
    eps1 = np.full((n_cycles, 6000), 600.0)
    # Sabit 12 L/dk ile 60 s sonunda tam 12 L ve sıfır debi değişimi
    fs1 = np.full((n_cycles, 600), 12.0)
    # PS1: ilk 500 örnek 100 bar, son 500 örnek 140 bar -> delta = +40 bar
    ps1 = np.full((n_cycles, 6000), 120.0)
    ps1[:, :500] = 100.0
    ps1[:, -500:] = 140.0

    np.savetxt(raw_dir / "EPS1.txt", eps1, delimiter="\t")
    np.savetxt(raw_dir / "FS1.txt", fs1, delimiter="\t")
    np.savetxt(raw_dir / "PS1.txt", ps1, delimiter="\t")


def test_physical_set_a_returns_only_cycle_id(tmp_path: Path) -> None:
    _write_synthetic_raw(tmp_path, n_cycles=4)
    df = physical(tmp_path, "A")
    assert list(df.columns) == ["cycle_id"]
    assert df.shape == (4, 1)
    assert df["cycle_id"].tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("set_id", ["B", "C"])
def test_physical_set_b_and_c_acceptance_values(tmp_path: Path, set_id: str) -> None:
    _write_synthetic_raw(tmp_path, n_cycles=3)
    df = physical(tmp_path, set_id)

    assert list(df.columns) == ["cycle_id", *PHYSICAL_COLUMNS]
    assert df.shape == (3, 5)
    assert np.allclose(df["EPS1__energy_wh"], 10.0)
    assert np.allclose(df["FS1__volume_l"], 12.0)
    assert np.allclose(df["PS1__delta_bar"], 40.0)
    assert np.allclose(df["FS1__delta_lpm"], 0.0)


def test_physical_invalid_set_id_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        physical(tmp_path, "D")


def test_measure_energy_and_etkb_factor(tmp_path: Path) -> None:
    csv_file = tmp_path / "energy.csv"
    out = measure(
        tag="unit_test_numpy",
        fn=lambda: int(np.arange(100_000).sum()),
        trial=1,
        repeats=2,
        csv_path=csv_file,
    )
    assert out == 4_999_950_000
    assert csv_file.exists()

    df = pd.read_csv(csv_file)
    assert list(df.columns) == ENERGY_COLUMNS
    assert len(df) == 1
    assert df.loc[0, "status"] == "ok"
    assert df.loc[0, "repeats"] == 2
    assert np.isclose(
        df.loc[0, "gco2e_per_run"],
        df.loc[0, "kwh_per_run"] * ETKB_2023_G_CO2E_PER_KWH,
    )
    # 0.001 kWh için 0.469 g CO2e katsayı kontrolü
    assert np.isclose(0.001 * ETKB_2023_G_CO2E_PER_KWH, 0.469)


def test_measure_unavailable_writes_empty_numbers(tmp_path: Path) -> None:
    csv_file = tmp_path / "energy.csv"
    with patch("src.energy.OfflineEmissionsTracker") as mock_cls:
        instance = mock_cls.return_value
        instance.final_emissions_data = None
        res = measure("broken_task", lambda: 42, trial=1, repeats=1, csv_path=csv_file)

    assert res == 42
    df = pd.read_csv(csv_file, keep_default_na=False)
    assert df.loc[0, "status"] == "unavailable"
    assert df.loc[0, "total_kwh"] == ""
    assert df.loc[0, "gco2e_per_run"] == ""