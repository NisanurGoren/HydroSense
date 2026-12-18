from pathlib import Path
import numpy as np
import pandas as pd

PHYSICAL_COLUMNS = [
    "EPS1__energy_wh",
    "FS1__volume_l",
    "PS1__delta_bar",
    "FS1__delta_lpm",
]


def _load_channel(raw_dir: Path, name: str) -> np.ndarray:
    path = Path(raw_dir) / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Kanal dosyası bulunamadı: {path}")
    arr = np.loadtxt(path, delimiter="\t", ndmin=2)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name}.txt içinde sonsuz veya NaN değer tespit edildi.")
    return arr


def physical(raw: Path, set_id: str) -> pd.DataFrame:
    """
    Set A için yalnızca cycle_id döndürür.
    Set B ve C için cycle_id ile birlikte 4 fiziksel özelliği hesaplar.
    """
    if set_id not in {"A", "B", "C"}:
        raise ValueError(f"Geçersiz set_id: {set_id}. 'A', 'B' veya 'C' olmalıdır.")

    raw_dir = Path(raw)
    eps1 = _load_channel(raw_dir, "EPS1")
    n_cycles = eps1.shape[0]
    cycle_id = np.arange(n_cycles, dtype=int)

    if set_id == "A":
        return pd.DataFrame({"cycle_id": cycle_id})

    fs1 = _load_channel(raw_dir, "FS1")
    ps1 = _load_channel(raw_dir, "PS1")

    if fs1.shape[0] != n_cycles or ps1.shape[0] != n_cycles:
        raise ValueError("EPS1, FS1 ve PS1 döngü (satır) sayıları eşleşmiyor.")
    if ps1.shape[1] < 500 or fs1.shape[1] < 50:
        raise ValueError("PS1 en az 500, FS1 en az 50 zaman noktası içermelidir.")

    # 100 Hz motor gücü (W) -> Wh: sum(P) / (100 * 3600)
    eps1_energy_wh = np.sum(eps1, axis=1) / (100.0 * 3600.0)

    # 10 Hz debi (L/dk) -> Litre: sum(Q) / (10 * 60)
    fs1_volume_l = np.sum(fs1, axis=1) / (10.0 * 60.0)

    # İlk 5 s (500 örnek) ve son 5 s (500 örnek) basınç farkı (bar)
    ps1_delta_bar = np.mean(ps1[:, -500:], axis=1) - np.mean(ps1[:, :500], axis=1)

    # İlk 5 s (50 örnek) ve son 5 s (50 örnek) debi farkı (L/dk)
    fs1_delta_lpm = np.mean(fs1[:, -50:], axis=1) - np.mean(fs1[:, :50], axis=1)

    return pd.DataFrame(
        {
            "cycle_id": cycle_id,
            "EPS1__energy_wh": eps1_energy_wh,
            "FS1__volume_l": fs1_volume_l,
            "PS1__delta_bar": ps1_delta_bar,
            "FS1__delta_lpm": fs1_delta_lpm,
        }
    )