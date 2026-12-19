
"""HydroSense - İstatistiksel ve spektral özellik çıkarma.

Sorumlu: Kişi 02 - Elif Nur Aydın
PRD sürümü: 1.2
"""

from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Kanal ve özellik tanımları
# --------------------------------------------------

CHANNELS = (
    "PS1", "PS2", "PS3", "PS4", "PS5", "PS6",
    "EPS1",
    "FS1", "FS2",
    "TS1", "TS2", "TS3", "TS4",
    "VS1", "CE", "CP", "SE",
)

FAST_CHANNELS = (
    "PS1", "PS2", "PS3", "PS4",
    "PS5", "PS6", "EPS1",
)

REDUCED_CHANNELS = (
    "PS1", "PS2", "EPS1", "FS1",
)

SAMPLE_RATES = {
    channel: (
        100 if channel in FAST_CHANNELS
        else 10 if channel in ("FS1", "FS2")
        else 1
    )
    for channel in CHANNELS
}

STAT_FEATURES = (
    "mean", "std", "min", "max",
)

SPECTRAL_FEATURES = (
    "rms", "dominant_hz", "entropy",
)

PHYSICAL_COLUMNS = (
    "EPS1__energy_wh",
    "FS1__volume_l",
    "PS1__delta_bar",
    "FS1__delta_lpm",
)

SIGNAL_COUNTS = {
    "A": 68,
    "B": 89,
    "C": 25,
}

TOTAL_COUNTS = {
    "A": 68,
    "B": 93,
    "C": 29,
}

N_CYCLES = 2205
DURATION_SECONDS = 60


# --------------------------------------------------
# 2. Veri doğrulama ve kanal okuma
# --------------------------------------------------

def _validate_set_id(set_id: str) -> None:
    """Geçerli deney setini kontrol eder."""

    if set_id not in ("A", "B", "C"):
        raise ValueError(
            f"Geçersiz set_id: {set_id}. "
            "A, B veya C olmalıdır."
        )


def _load_channel(raw: Path, channel: str) -> np.ndarray:
    """Bir sensör dosyasını okur ve doğrular."""

    path = Path(raw) / f"{channel}.txt"

    if not path.is_file():
        raise FileNotFoundError(
            f"Sensör dosyası bulunamadı: {path}"
        )

    values = np.loadtxt(
        path,
        delimiter="\t",
        ndmin=2,
    )

    expected_shape = (
        N_CYCLES,
        SAMPLE_RATES[channel] * DURATION_SECONDS,
    )

    if values.shape != expected_shape:
        raise ValueError(
            f"{channel}: beklenen boyut {expected_shape}, "
            f"gerçek boyut {values.shape}."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            f"{channel}: NaN veya sonsuz değer bulundu."
        )

    return values


# --------------------------------------------------
# 3. İstatistiksel özellikler
# --------------------------------------------------

def _statistical_features(
    values: np.ndarray,
) -> dict[str, np.ndarray]:
    """Her deney döngüsünün dört temel özelliğini çıkarır."""

    return {
        "mean": np.mean(values, axis=1),
        "std": np.std(values, axis=1, ddof=0),
        "min": np.min(values, axis=1),
        "max": np.max(values, axis=1),
    }


# --------------------------------------------------
# 4. RMS, FFT ve spektral entropi
# --------------------------------------------------

def _spectral_features(
    values: np.ndarray,
) -> dict[str, np.ndarray]:
    """100 Hz sensörler için ek sinyal özelliklerini hesaplar."""

    n_samples = values.shape[1]
    n_cycles = values.shape[0]

    # RMS, orijinal sinyal üzerinden hesaplanır.
    rms = np.sqrt(
        np.mean(np.square(values), axis=1)
    )

    dominant_hz = np.zeros(n_cycles, dtype=float)
    entropy = np.zeros(n_cycles, dtype=float)

    # Sabit sinyallerde baskın frekans ve entropi sıfırdır.
    constant_mask = (
        np.max(values, axis=1)
        == np.min(values, axis=1)
    )

    window = np.hanning(n_samples)

    # 100 Hz için örnekleme aralığı 0.01 saniyedir.
    frequencies = np.fft.rfftfreq(
        n_samples,
        d=0.01,
    )[1:]

    # DC bileşeni çıkarıldıktan sonraki kutu sayısı.
    k = frequencies.size

    # Bellek kullanımını sınırlamak için döngüler
    # ayrı ayrı işlenir.
    for i in range(n_cycles):

        if constant_mask[i]:
            continue

        row = values[i]

        # DC bileşeninin etkisini azalt.
        centered = row - np.mean(row)

        # Spektral sızıntıyı azaltmak için Hann penceresi.
        windowed = centered * window

        # Gerçek değerli sinyal için FFT.
        spectrum = np.fft.rfft(windowed)

        # Sıfır frekans kutusunu çıkar.
        power = np.abs(spectrum[1:]) ** 2

        total_power = np.sum(power)

        if total_power <= 0:
            continue

        # En güçlü frekans bileşeni.
        dominant_hz[i] = frequencies[
            np.argmax(power)
        ]

        # Normalize edilmiş güç spektrumu.
        probabilities = power / total_power

        positive = probabilities[
            probabilities > 0
        ]

        if k > 1:
            entropy[i] = (
                -np.sum(positive * np.log(positive))
                / np.log(k)
            )

    return {
        "rms": rms,
        "dominant_hz": dominant_hz,
        "entropy": entropy,
    }


# --------------------------------------------------
# 5. Beklenen sütun sıralaması
# --------------------------------------------------

def _signal_columns(set_id: str) -> list[str]:
    """PRD'ye uygun sinyal sütunlarını döndürür."""

    _validate_set_id(set_id)

    channels = (
        REDUCED_CHANNELS
        if set_id == "C"
        else CHANNELS
    )

    columns = ["cycle_id"]

    for channel in channels:

        for feature in STAT_FEATURES:
            columns.append(f"{channel}__{feature}")

        if (
            set_id in ("B", "C")
            and channel in FAST_CHANNELS
        ):
            for feature in SPECTRAL_FEATURES:
                columns.append(
                    f"{channel}__{feature}"
                )

    return columns


# --------------------------------------------------
# 6. Set A, B ve C sinyal özellikleri
# --------------------------------------------------

def signal(raw: Path, set_id: str) -> pd.DataFrame:
    """Ham sensör verilerini özellik tablosuna dönüştürür.

    Set A: 68 sinyal özelliği.
    Set B: 89 sinyal özelliği.
    Set C: 25 sinyal özelliği.

    cycle_id özellik sayısına dahil değildir.
    """

    _validate_set_id(set_id)

    channels = (
        REDUCED_CHANNELS
        if set_id == "C"
        else CHANNELS
    )

    data = {
        "cycle_id": np.arange(N_CYCLES, dtype=int)
    }

    # Her seferinde yalnızca bir kanal okunur.
    for channel in channels:

        values = _load_channel(raw, channel)

        stats = _statistical_features(values)

        for name, result in stats.items():
            data[f"{channel}__{name}"] = result

        if (
            set_id in ("B", "C")
            and channel in FAST_CHANNELS
        ):
            spectral = _spectral_features(values)

            for name, result in spectral.items():
                data[f"{channel}__{name}"] = result

        del values

    result = pd.DataFrame(data)

    if list(result.columns) != _signal_columns(set_id):
        raise ValueError(
            f"Set {set_id}: sütun sırası hatalı."
        )

    if result.shape[1] != SIGNAL_COUNTS[set_id] + 1:
        raise ValueError(
            f"Set {set_id}: özellik sayısı hatalı."
        )

    if not np.isfinite(
        result.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"Set {set_id}: geçersiz sayısal değer bulundu."
        )

    return result


# --------------------------------------------------
# 7. Tablo doğrulama
# --------------------------------------------------

def _validate_table(
    table: pd.DataFrame,
    name: str,
) -> None:
    """Kimlikleri ve sayısal değerleri doğrular."""

    if not isinstance(table, pd.DataFrame):
        raise TypeError(
            f"{name}: pandas DataFrame olmalıdır."
        )

    if table.empty:
        raise ValueError(
            f"{name}: tablo boş olamaz."
        )

    if not table.columns.is_unique:
        raise ValueError(
            f"{name}: tekrarlanan sütun adı bulundu."
        )

    if "cycle_id" not in table.columns:
        raise ValueError(
            f"{name}: cycle_id sütunu bulunamadı."
        )

    if table["cycle_id"].isna().any():
        raise ValueError(
            f"{name}: eksik cycle_id bulundu."
        )

    if table["cycle_id"].duplicated().any():
        raise ValueError(
            f"{name}: tekrarlanan cycle_id bulundu."
        )

    if not all(
        pd.api.types.is_numeric_dtype(dtype)
        and not pd.api.types.is_complex_dtype(dtype)
        for dtype in table.dtypes
    ):
        raise ValueError(
            f"{name}: sayısal olmayan sütun bulundu."
        )

    if not np.isfinite(
        table.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"{name}: NaN veya sonsuz değer bulundu."
        )

    ids = table["cycle_id"].to_numpy(dtype=float)

    if np.any(ids < 0) or np.any(ids != np.floor(ids)):
        raise ValueError(
            f"{name}: geçersiz cycle_id bulundu."
        )


# --------------------------------------------------
# 8. Sinyal ve fiziksel özellikleri birleştirme
# --------------------------------------------------

def combine(
    signal_df: pd.DataFrame,
    physical_df: pd.DataFrame,
    set_id: str,
) -> pd.DataFrame:
    """Sinyal ve fiziksel özellikleri bire bir birleştirir.

    Set A: 68 model özelliği.
    Set B: 93 model özelliği.
    Set C: 29 model özelliği.
    """

    _validate_set_id(set_id)

    _validate_table(signal_df, "Sinyal tablosu")
    _validate_table(physical_df, "Fiziksel tablo")

    expected_signal = _signal_columns(set_id)

    expected_physical = (
        ["cycle_id"]
        if set_id == "A"
        else ["cycle_id", *PHYSICAL_COLUMNS]
    )

    if set(signal_df.columns) != set(expected_signal):
        raise ValueError(
            f"Set {set_id}: sinyal sütunları hatalı."
        )

    if set(physical_df.columns) != set(expected_physical):
        raise ValueError(
            f"Set {set_id}: fiziksel sütunlar hatalı."
        )

    signal_ids = set(signal_df["cycle_id"])
    physical_ids = set(physical_df["cycle_id"])

    if signal_ids != physical_ids:
        raise ValueError(
            "Sinyal ve fiziksel tablo kimlikleri eşleşmiyor."
        )

    # Sütun sıralamasını PRD'ye göre sabitle.
    signal_df = signal_df[expected_signal]
    physical_df = physical_df[expected_physical]

    result = signal_df.merge(
        physical_df,
        on="cycle_id",
        validate="one_to_one",
    )

    result = (
        result
        .sort_values("cycle_id")
        .reset_index(drop=True)
    )

    expected_columns = (
        expected_signal + expected_physical[1:]
    )

    result = result[expected_columns]

    if result.shape[1] != TOTAL_COUNTS[set_id] + 1:
        raise ValueError(
            f"Set {set_id}: birleşik özellik sayısı hatalı."
        )

    _validate_table(result, "Birleşik tablo")

    return result
