"""HydroSense deney aşamalarının komut satırı ve sözleşme kontrolleri."""

import argparse
import hashlib
import json
import math
import re
from importlib import import_module
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pandas import DataFrame

RAW = Path("data/raw")
OUT = Path("artifacts")
SETS = {"A": (68, 0), "B": (89, 4), "C": (25, 4)}
MODELS = ("rf", "knn", "svm", "mlp")
PHYSICAL = ["EPS1__energy_wh", "FS1__volume_l", "PS1__delta_bar", "FS1__delta_lpm"]
RECORD = OUT / "cv_contract.json"
LOCK = OUT / "test_status.json"
CV_PENDING = OUT / "cv_pending.json"


def load(name: str, phase: str) -> ModuleType:
    """Yalnız doğrudan eksik ekip modülüne aşama bilgisi ekler."""
    try:
        return import_module(f"src.{name}")
    except ModuleNotFoundError as exc:
        if exc.name != f"src.{name}":
            raise
        raise RuntimeError(f"{phase} aşaması için src.{name} modülü eksik.") from exc


def checked(df: "DataFrame", width: int, label: str) -> "DataFrame":
    """Döngü anahtarını ve sonlu sayısal tabloyu doğrulayıp sıralar."""
    import numpy as np
    import pandas as pd

    if not isinstance(df, pd.DataFrame) or df.shape != (2205, width):
        raise ValueError(f"{label}: beklenen DataFrame boyutu (2205, {width})")
    if not df.columns.is_unique or "cycle_id" not in df:
        raise ValueError(f"{label}: tekrarlı sütun veya eksik cycle_id")
    if df.isna().any().any() or any(t.kind not in "iuf" for t in df.dtypes):
        raise ValueError(f"{label}: eksik veya sayısal olmayan değer")
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError(f"{label}: sonsuz değer")
    if not df.cycle_id.is_unique or set(df.cycle_id) != set(range(2205)):
        raise ValueError(f"{label}: eksik veya tekrarlı cycle_id")
    return df.sort_values("cycle_id").reset_index(drop=True)


def validate_splits(df: "DataFrame") -> "DataFrame":
    """Bölme şemasını, sınıfları ve test dahil grup ayrıklığını denetler."""
    df = checked(df, 4, "splits")
    if list(df) != ["cycle_id", "y", "group", "fold"]:
        raise ValueError("Bölme sütunları veya sırası hatalı.")
    if set(df.y) != {0, 1, 2} or set(df.fold) != set(range(-1, 5)):
        raise ValueError("Geçersiz sınıf veya fold.")
    if (df.groupby("group").fold.nunique() != 1).any():
        raise ValueError("Aynı grup birden fazla bölümde.")
    if (df.groupby("fold").y.nunique() != 3).any():
        raise ValueError("Her doğrulama katında ve testte üç sınıf bulunmalı.")
    return df


def feature_table(df: "DataFrame", count: int, label: str) -> "DataFrame":
    """Özelliklere hedef veya bölme bilgisi karışmasını engeller."""
    df = checked(df, count + 1, label)
    if {str(c).strip().lower() for c in df} & {"y", "group", "fold"}:
        raise ValueError(f"{label}: hedef veya bölme sütunu")
    return df.set_index("cycle_id").reset_index()


def signal_schema(columns: list[str], key: str) -> None:
    """Ayırıcıdan bağımsız kanal ve istatistik çiftlerini denetler."""
    from src.data import CHANNELS

    channels = ["PS1", "PS2", "EPS1", "FS1"] if key == "C" else list(CHANNELS)
    expected = {}
    for channel in channels:
        stats = ["mean", "std", "min", "max"]
        if key != "A" and CHANNELS[channel] == 100:
            stats += ["rms", "dominant_hz", "entropy"]
        for stat in stats:
            token = stat.replace("_", "")
            expected[channel.lower() + token] = (channel, stat)
            expected[token + channel.lower()] = (channel, stat)
    actual = [expected.get(re.sub("[^a-z0-9]", "", str(c).lower())) for c in columns]
    if set(actual) != set(expected.values()):
        raise ValueError(f"{key}: kanal veya istatistik eksik.")
    order = [pair[0] for pair in actual]
    if key == "C" and order != sorted(order, key=channels.index):
        raise ValueError("C kanal sırası hatalı.")


def compare(left: "DataFrame", right: "DataFrame", label: str) -> None:
    """Anahtar sıralı tablolarda ortak değerleri toleransla karşılaştırır."""
    import numpy as np

    if not set(right).issubset(left) or not np.allclose(
            left[right.columns].to_numpy(dtype=float), right.to_numpy(dtype=float),
            rtol=1e-6, atol=1e-9):
        raise ValueError(f"{label}: eksik sütun veya tutarsız özellik değeri")


def build(features: ModuleType, physics: ModuleType) -> dict[str, "DataFrame"]:
    """Üç seti üretir ve ekip birleştirmesini bire bir eşleşmeyle doğrular."""
    tables = {}
    for key, (s, p) in SETS.items():
        signal = feature_table(features.signal(RAW, key), s, f"{key} signal")
        physical = feature_table(physics.physical(RAW, key), p, f"{key} physical")
        signal_schema(list(signal)[1:], key)
        if list(physical)[1:] != PHYSICAL[:p]:
            raise ValueError(f"{key}: fiziksel özellik sırası hatalı.")
        reference = signal.merge(physical, on="cycle_id", validate="one_to_one")
        table = feature_table(features.combine(signal, physical, key), s + p, f"{key} combine")
        if set(table) != set(reference) or (p and list(table)[-p:] != PHYSICAL):
            raise ValueError(f"{key}: birleşik sütunlar hatalı.")
        signal_schema(list(table)[1:s + 1], key)
        compare(table, reference, key)
        tables[key] = table
    return tables


def feature_digest(table: "DataFrame") -> str:
    """Döngü ve sütun sırasından bağımsız, kayıpsız sayısal SHA-256 üretir."""
    ordered = table.sort_values("cycle_id")
    columns = ["cycle_id", *sorted(c for c in ordered if c != "cycle_id")]
    sha = hashlib.sha256(json.dumps(columns, ensure_ascii=False).encode("utf-8"))
    for column in columns:
        # Tam değerleri türden bağımsız yaz, kesirleri yuvarlamadan koru.
        values = ordered[column].tolist()
        tokens = (str(int(v)) if v == int(v) else float(v).hex() for v in values)
        sha.update(b"\n")
        sha.update("\n".join(tokens).encode("ascii"))
    return sha.hexdigest()


def digest(path: Path) -> str:
    """Metin çıktılarını LF ve CRLF farkından bağımsız özetler."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def result_files() -> dict[str, str]:
    """Deney çıktılarının göreli yollarını ve özetlerini kaydeder."""
    files = [OUT / name for name in ("cv_summary.csv", "test_summary.csv",
             "set_deltas.csv", "runs.csv", "predictions.csv")]
    for folder in ("runs", "predictions"):
        files.extend((OUT / folder).rglob("*.csv"))
    return {p.relative_to(OUT).as_posix(): digest(p) for p in files if p.is_file()}


def read_json(path: Path) -> dict:
    """Eksik veya bozuk JSON nesnesini reddeder."""
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path} eksik veya bozuk.") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"{path} JSON nesnesi olmalı.")
    return obj


def selection() -> str:
    """Seçim kaydının alanlarını doğrular ve özetini döndürür."""
    path = OUT / "selection.json"
    obj = read_json(path)
    if (obj.get("set") not in tuple(SETS) or obj.get("model") not in MODELS
            or not isinstance(obj.get("params"), dict)):
        raise ValueError("selection.json set, model veya params geçersiz.")
    for metric in ("f1_macro_mean", "recall_2_mean"):
        value = obj.get(metric)
        if type(value) not in (int, float) or not 0 <= value <= 1 or not math.isfinite(value):
            raise ValueError(f"selection.json {metric} geçersiz.")
    return digest(path)


def prepare_in(stage: Path) -> "DataFrame":
    """Mevcut CV çıktılarını koruyarak veri raporlarını geçici dizine üretir."""
    from src import data

    original = data.OUT
    for name in ("split_metadata.json", "data_quality.csv"):
        if (OUT / name).is_file():
            copy2(OUT / name, stage / name)
    try:
        data.OUT = stage
        splits = validate_splits(data.prepare(RAW))
    finally:
        data.OUT = original
    splits.to_csv(stage / "splits.csv", index=False, lineterminator="\n")
    return splits


def publish(stage: Path) -> None:
    """Hazır dosyaları değiştirir, taşıma hatasında önceki sürümleri geri alır."""
    files = list(stage.iterdir())
    backup = stage / "backup"
    backup.mkdir()
    written = []
    try:
        for file in files:
            dest = OUT / file.name
            if dest.exists():
                copy2(dest, backup / file.name)
            file.replace(dest)
            written.append(dest)
    except OSError:
        for dest in reversed(written):
            old = backup / dest.name
            if old.exists():
                old.replace(dest)
            else:
                dest.unlink()
        raise


def finish_cv(train: ModuleType, signature: str, schema: dict[str, list[str]],
              hashes: dict[str, str]) -> None:
    """Başarılı seçimden sonra bekleyen CV kaydını atomik olarak yayımlar."""
    train.select()
    result = {"splits": signature, "columns": schema, "selection": selection(),
              "feature_sha256": hashes, "results": result_files()}
    CV_PENDING.write_text(json.dumps(result, indent=2), encoding="utf-8")
    CV_PENDING.replace(RECORD)


def experiment(phase: str) -> None:
    """İstenen aşamayı doğrulanmış verilerle ve tek seferlik test korumasıyla yürütür."""
    if phase not in ("cv", "test", "energy"):
        raise ValueError("Geçersiz aşama.")
    if phase in ("cv", "test"):
        if LOCK.exists():
            raise RuntimeError("Bağımsız test başlamış veya tamamlanmış. Tekrar engellendi.")
        if CV_PENDING.exists():
            raise RuntimeError("Yarım kalan CV kaydı var. Çıktıları inceleyin.")
    if phase == "cv":
        if RECORD.exists() or (OUT / "selection.json").exists() or result_files():
            raise ValueError("Önceki cv_contract.json, selection.json veya deney çıktıları var. "
                             "Yeni CV için ayrı ve temiz bir çalışma dizini kullanın.")
    if phase == "test":
        selected = selection()
        contract = read_json(RECORD)
        if selected != contract.get("selection"):
            raise ValueError("CV seçimi değişti.")
        if contract.get("results") != result_files():
            raise ValueError("CV sonuç dosyaları değişti veya doğrulama kaydı eksik.")
    if phase == "energy":
        print("Enerji ölçümü sırasında eş zamanlı başka eğitim çalıştırmayın.", flush=True)
        energy = load("energy", phase)
    else:
        features = load("features", phase)
        physics = load("physics", phase)
        train = load("train", phase)

    OUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUT) as folder:
        stage = Path(folder)
        splits = prepare_in(stage)
        signature = digest(stage / "splits.csv")
        if phase == "test" or RECORD.exists():
            saved = read_json(RECORD).get("splits")
            previous = OUT / "splits.csv"
            if not previous.is_file() or digest(previous) != saved or signature != saved:
                raise ValueError("CV bölmeleri değişti. Önceki dosyalar korunuyor.")
        if phase == "energy":
            publish(stage)
            energy.benchmark(RAW, splits)
            return

        tables = build(features, physics)
        schema = {k: list(df) for k, df in tables.items()}
        hashes = {k: feature_digest(df) for k, df in tables.items()}
        if phase == "test":
            for field, current, label in (("columns", schema, "sütunları"),
                                          ("feature_sha256", hashes, "değerleri")):
                saved_sets = contract.get(field)
                if not isinstance(saved_sets, dict):
                    raise ValueError(f"CV kaydında {field} eksik veya bozuk. Test engellendi.")
                changed = [k for k in SETS if saved_sets.get(k) != current[k]]
                if changed:
                    raise ValueError(f"{', '.join(changed)} setinde CV özellik {label} değişti.")
        compare(tables["B"], tables["C"], "B/C")
        for key, table in tables.items():
            table.to_csv(stage / f"features_{key}.csv", index=False, encoding="utf-8")
        marker = LOCK if phase == "test" else CV_PENDING
        with marker.open("x", encoding="utf-8") as handle:
            json.dump({"status": "started"}, handle)
        publish(stage)

    for key, table in tables.items():
        for name in MODELS:
            try:
                train.run(table.copy(), splits.copy(), name, key, phase)
            except Exception as exc:
                raise RuntimeError(f"{phase} başarısız, set={key}, model={name}: {exc}") from exc

    if phase == "cv":
        finish_cv(train, signature, schema, hashes)
    else:
        train.summarize()
        LOCK.write_text('{"status":"completed"}', encoding="utf-8")


def main() -> None:
    """Komut satırından tek bir HydroSense aşamasını başlatır."""
    parser = argparse.ArgumentParser(description="HydroSense deneylerini proje kökünden çalıştırır.")
    parser.add_argument("--phase", required=True, choices=["cv", "test", "energy"],
                        help="cv: çapraz doğrulama ve seçim, test: bağımsız değerlendirme, "
                             "energy: tek başına enerji ölçümü")
    args = parser.parse_args()
    try:
        experiment(args.phase)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"Hata: {exc}\n")


if __name__ == "__main__":
    main()
