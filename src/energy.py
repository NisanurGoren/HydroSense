from pathlib import Path
import time
from typing import Any, Callable, TypeVar
import numpy as np
import pandas as pd
from codecarbon import OfflineEmissionsTracker

T = TypeVar("T")

ETKB_2023_G_CO2E_PER_KWH = 469.0
ENERGY_COLUMNS = [
    "tag",
    "trial",
    "repeats",
    "seconds",
    "total_kwh",
    "kwh_per_run",
    "gco2e_per_run",
    "status",
]


def _append_energy_row(row: dict[str, Any], csv_path: Path | str) -> None:
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df_row = pd.DataFrame([row], columns=ENERGY_COLUMNS)
    write_header = not path.exists() or path.stat().st_size == 0
    df_row.to_csv(path, mode="a", header=write_header, index=False, encoding="utf-8")


def measure(
    tag: str,
    fn: Callable[[], T],
    trial: int = 1,
    repeats: int = 1,
    csv_path: Path | str = "artifacts/energy.csv",
) -> T:
    """
    fn çağrısını `repeats` kez çalıştırır, CodeCarbon ile toplam enerjiyi ölçer,
    sonucu `artifacts/energy.csv` dosyasına ekler ve fn'in son çıktısını döndürür.
    """
    if repeats < 1:
        raise ValueError("repeats en az 1 olmalıdır.")

    tracker = OfflineEmissionsTracker(
        project_name=tag,
        country_iso_code="TUR",
        save_to_file=False,
        log_level="error",
    )

    result: Any = None
    total_kwh: float | None = None
    duration_sec: float | None = None
    status = "unavailable"

    start_time = time.perf_counter()
    tracker.start()
    try:
        for _ in range(repeats):
            result = fn()
    finally:
        tracker.stop()
        duration_sec = time.perf_counter() - start_time
        emissions_data = getattr(tracker, "final_emissions_data", None)
        if emissions_data is not None and emissions_data.energy_consumed is not None:
            val = float(emissions_data.energy_consumed)
            if np.isfinite(val) and val > 0.0:
                total_kwh = val
                status = "ok"

    if status == "ok" and total_kwh is not None and duration_sec is not None:
        kwh_per_run = total_kwh / repeats
        gco2e_per_run = kwh_per_run * ETKB_2023_G_CO2E_PER_KWH
        row = {
            "tag": tag,
            "trial": trial,
            "repeats": repeats,
            "seconds": round(duration_sec, 6),
            "total_kwh": total_kwh,
            "kwh_per_run": kwh_per_run,
            "gco2e_per_run": gco2e_per_run,
            "status": "ok",
        }
    else:
        row = {
            "tag": tag,
            "trial": trial,
            "repeats": repeats,
            "seconds": "",
            "total_kwh": "",
            "kwh_per_run": "",
            "gco2e_per_run": "",
            "status": "unavailable",
        }

    _append_energy_row(row, csv_path)
    return result


def _calibrate_repeats(fn: Callable[[], Any], min_seconds: float = 15.0) -> int:
    """Isınma turu yapar ve işin en az `min_seconds` süreceği tekrar sayısını belirler."""
    t0 = time.perf_counter()
    fn()
    elapsed = time.perf_counter() - t0
    if elapsed <= 0.0:
        return 1
    return max(1, int(np.ceil(min_seconds / elapsed)))


def benchmark(
    raw: Path,
    splits: pd.DataFrame,
    csv_path: Path | str = "artifacts/energy.csv",
    min_seconds: float = 15.0,
    n_trials: int = 3,
) -> pd.DataFrame:
    """
    PRD §2 ve §5 uyarınca yalnızca geliştirme satırlarıyla (fold != -1)
    3 özellik seti + 12 model-set çifti için 3'er tekrarlı (toplam 45 kayıt)
    enerji ve karbon ölçümü yapar.
    """
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from src.classical import build as build_classical
    from src.features import combine, signal
    from src.neural import build as build_neural
    from src.physics import physical

    raw_dir = Path(raw)
    dev_mask = splits["fold"] != -1
    y_dev = splits.loc[dev_mask, "y"].to_numpy()

    # 1. Özellik çıkarma ölçümleri (features_A, features_B, features_C)
    features_by_set: dict[str, pd.DataFrame] = {}
    for set_id in ("A", "B", "C"):
        def _extract(sid: str = set_id) -> pd.DataFrame:
            sig_df = signal(raw_dir, sid)
            phys_df = physical(raw_dir, sid)
            return combine(sig_df, phys_df, sid)

        repeats = _calibrate_repeats(_extract, min_seconds=min_seconds)
        feat_df = None
        for trial in range(1, n_trials + 1):
            feat_df = measure(
                tag=f"features_{set_id}",
                fn=_extract,
                trial=trial,
                repeats=repeats,
                csv_path=csv_path,
            )
        features_by_set[set_id] = feat_df

    # 2. Model eğitim ölçümleri (fit_{set_id}_{model})
    model_builders: dict[str, Callable[[], Any]] = {
        "rf": lambda: build_classical("rf"),
        "knn": lambda: make_pipeline(StandardScaler(), build_classical("knn")),
        "svm": lambda: make_pipeline(StandardScaler(), build_neural("svm")),
        "mlp": lambda: make_pipeline(StandardScaler(), build_neural("mlp")),
    }

    for set_id in ("A", "B", "C"):
        feat_df = features_by_set[set_id]
        X_dev = feat_df.loc[dev_mask].drop(columns=["cycle_id"]).to_numpy()

        for model_name, builder in model_builders.items():
            def _fit(b: Callable[[], Any] = builder, X: np.ndarray = X_dev) -> Any:
                est = b()
                est.fit(X, y_dev)
                return est

            repeats = _calibrate_repeats(_fit, min_seconds=min_seconds)
            for trial in range(1, n_trials + 1):
                measure(
                    tag=f"fit_{set_id}_{model_name}",
                    fn=_fit,
                    trial=trial,
                    repeats=repeats,
                    csv_path=csv_path,
                )

    return pd.read_csv(csv_path)