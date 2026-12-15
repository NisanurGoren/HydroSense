"""HydroSense döngülerini doğrular ve grup bazlı bölmeleri hazırlar."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

OUT = Path("artifacts")
N = 2205
LABELS = ["Kaçak yok", "Zayıf kaçak", "Şiddetli kaçak"]
CHANNELS = {
    **dict.fromkeys("PS1 PS2 PS3 PS4 PS5 PS6 EPS1".split(), 100),
    **dict.fromkeys(["FS1", "FS2"], 10),
    **dict.fromkeys("TS1 TS2 TS3 TS4 VS1 CE CP SE".split(), 1),
}


def read_matrix(path: Path, columns: int) -> np.ndarray:
    """Başlıksız matrisi sırasını koruyarak okur ve doğrular."""
    if not path.is_file():
        raise FileNotFoundError(f"Eksik dosya: {path}")
    try:
        a = np.loadtxt(path, delimiter="\t", ndmin=2, comments=None)
    except ValueError as exc:
        raise ValueError(f"{path.name}: eksik veya hatalı alan: {exc}") from exc
    if a.shape != (N, columns):
        raise ValueError(f"{path.name}: boyut {a.shape}, beklenen {(N, columns)}")
    missing = np.isnan(a).sum()
    infinite = np.isinf(a).sum()
    if missing or infinite:
        raise ValueError(f"{path.name}: eksik={missing}, sonsuz={infinite}")
    return a


def read_profile(raw: Path) -> np.ndarray:
    """Hedef sınıfları dönüştürmeden önce denetler."""
    profile = read_matrix(raw / "profile.txt", 5)
    invalid = ~np.isin(profile[:, 2], [0, 1, 2])
    if invalid.any():
        raise ValueError(f"profile.txt: {invalid.sum()} geçersiz hedef etiketi")
    return profile


def quality_stats(a: np.ndarray) -> dict:
    """Kanal genelinde betimsel IQR istatistiklerini ham veriyi değiştirmeden hesaplar."""
    q1, q3 = np.percentile(a, [25, 75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outside = np.count_nonzero((a < low) | (a > high))
    return dict(min=a.min(), max=a.max(), mean=a.mean(), std=a.std(),
                q1=q1, q3=q3, iqr=iqr, lower=low, upper=high,
                outside_count=outside, outside_pct=100 * outside / a.size)


def analyze_sensors(raw: Path) -> pd.DataFrame:
    """Kanalları tek tek okur, yalnızca tümü geçerliyse raporu döndürür."""
    rows = []
    for channel, hz in CHANNELS.items():
        path = raw / f"{channel}.txt"
        a = read_matrix(path, hz * 60)
        rows.append(dict(file=path.name, channel=channel, hz=hz,
                         expected_rows=N, rows=a.shape[0], expected_cols=hz * 60,
                         cols=a.shape[1], missing=0, infinite=0, shape_ok=True,
                         **quality_stats(a)))
        del a
    return pd.DataFrame(rows)


def consecutive_groups(profile: np.ndarray) -> np.ndarray:
    """İlk dört koşuldan biri değiştiğinde yeni bir grup başlatır."""
    changes = np.any(profile[1:, :4] != profile[:-1, :4], axis=1)
    return np.cumsum(np.r_[False, changes])


def valid_pair(y: np.ndarray, groups: np.ndarray, a: np.ndarray, b: np.ndarray) -> bool:
    """İki bölümde sınıf kapsamını ve grup ayrıklığını sınar."""
    return (np.unique(y[a]).size == np.unique(y[b]).size == 3
            and not np.intersect1d(groups[a], groups[b]).size)


def inner_folds(y: np.ndarray, groups: np.ndarray, dev: np.ndarray,
                test: np.ndarray, seed: int) -> np.ndarray | None:
    """Göreli indeksleri döngülere taşır ve kapsamı denetler."""
    folds = np.full(len(y), -1)
    visits = np.zeros(len(y), dtype=int)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for k, (tr, va) in enumerate(cv.split(dev, y[dev], groups[dev])):
        train, val = dev[tr], dev[va]
        if not (valid_pair(y, groups, train, val)
                and valid_pair(y, groups, train, test)
                and valid_pair(y, groups, val, test)):
            return None
        visits[val] += 1
        folds[val] = k
    if np.all(visits[dev] == 1) and not visits[test].any():
        return folds
    return None


def split_cycles(y: np.ndarray, consecutive: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Yöntem, tohum ve dış kat sırasıyla ilk geçerli adayı seçer."""
    ids = np.arange(len(y))
    for method, groups in [("consecutive", consecutive), ("blocks_20", ids // 20)]:
        if np.unique(groups).size < 6 or np.bincount(y, minlength=3).min() < 6:
            continue
        for seed in range(42, 53):
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            for outer, (dev, test) in enumerate(cv.split(ids, y, groups)):
                if not valid_pair(y, groups, dev, test):
                    continue
                if np.bincount(y[dev], minlength=3).min() < 5:
                    continue
                folds = inner_folds(y, groups, dev, test, seed)
                if folds is None:
                    continue
                frame = pd.DataFrame(dict(cycle_id=ids, y=y, group=groups, fold=folds))
                meta = dict(random_state=seed, outer_fold=outer, grouping=method,
                            total=len(y), development=len(dev), test=len(test),
                            development_pct=100 * len(dev) / len(y),
                            test_pct=100 * len(test) / len(y),
                            total_groups=np.unique(groups).size,
                            checks=dict(groups_pairwise_disjoint=True, all_classes=True,
                                        validation_once=True, test_excluded=True))
                if method != "consecutive" or seed != 42:
                    meta["fallback_reason"] = "Önceki adaylar sınıf veya grup kontrollerini geçemedi."
                return frame, meta
    raise ValueError("42–52 tohumları ve 20 döngülük bloklarla geçerli bölme bulunamadı.")


def fold_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Her bölümün grup ve sınıf sayılarını hesaplar."""
    parts = [(-1, "test", df.fold == -1)]
    for k in range(5):
        parts.extend([(k, "train", (df.fold >= 0) & (df.fold != k)),
                      (k, "validation", df.fold == k)])
    rows = []
    for k, name, mask in parts:
        part = df[mask]
        row = dict(fold=k, subset=name, count=len(part), groups=part.group.nunique())
        for i in range(3):
            count = (part.y == i).sum()
            row[f"class_{i}"] = count
            row[f"pct_{i}"] = 100 * count / len(part)
        rows.append(row)
    return pd.DataFrame(rows)


def sensor_signature(raw: Path) -> dict:
    """Ölçüm dosyalarının konum, boyut ve değişiklik zamanını kaydeder."""
    signature = {}
    for name in CHANNELS:
        path = raw / f"{name}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Eksik sensör dosyası: {path}")
        stat = path.stat()
        signature[str(path.resolve())] = [stat.st_size, stat.st_mtime_ns]
    return signature


def prepare(raw: Path) -> pd.DataFrame:
    """Kaliteyi doğrular, raporları yazar ve döngü sıralı bölmeleri döndürür."""
    return _prepare(raw, force_quality=False)


def _prepare(raw: Path, force_quality: bool) -> pd.DataFrame:
    """Tam analizde önbelleği atlar ve doğrulanmış tabloları kaydeder."""
    profile = read_profile(raw)
    y = profile[:, 2].astype(int)
    counts = np.bincount(y, minlength=3)
    classes = pd.DataFrame(dict(y=range(3), label=LABELS, count=counts,
                                percentage=100 * counts / N))
    signature = sensor_signature(raw)
    metadata = OUT / "split_metadata.json"
    report = OUT / "data_quality.csv"
    previous = {}
    if metadata.exists() and report.exists():
        try:
            previous = json.loads(metadata.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            previous = {}
        if not isinstance(previous, dict):
            previous = {}
    quality = None
    if (force_quality or previous.get("sensors") != signature
            or previous.get("quality_sha256") != hashlib.sha256(report.read_bytes()).hexdigest()):
        quality = analyze_sensors(raw)

    consecutive = consecutive_groups(profile)
    df, meta = split_cycles(y, consecutive)
    if any((OUT / name).exists() for name in
           ("cv_pending.json", "cv_contract.json", "test_status.json")):
        saved = OUT / "splits.csv"
        if not saved.is_file() or not df.equals(pd.read_csv(saved)):
            raise ValueError("Kayıtlı deney bölmeleri farklı veya eksik. Çıktılar korunuyor.")
        return df
    groups = df.groupby("group").agg(start=("cycle_id", "min"), end=("cycle_id", "max"),
                                     size=("cycle_id", "size")).reset_index()
    sizes = groups["size"]
    combinations, freq = np.unique(profile, axis=0, return_counts=True)
    meta.update(sensors=signature, sklearn_version=sklearn.__version__,
                profile_sha256=hashlib.sha256((raw / "profile.txt").read_bytes()).hexdigest(),
                profile_missing=0, profile_infinite=0, invalid_labels=0,
                unique_profiles=len(combinations), repeated_profiles=int((freq > 1).sum()),
                duplicate_rows=N - len(combinations), imbalance_ratio=float(counts.max()/counts.min()),
                consecutive_groups=int(consecutive[-1]+1),
                group_sizes=dict(min=int(sizes.min()), max=int(sizes.max()),
                                 mean=float(sizes.mean()), median=float(sizes.median())))
    tables = dict(classes=classes, groups=groups, fold_summary=fold_summary(df), splits=df)
    if quality is not None:
        tables["data_quality"] = quality
    OUT.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8", lineterminator="\n")
    meta["quality_sha256"] = hashlib.sha256(report.read_bytes()).hexdigest()
    metadata.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return df


if __name__ == "__main__":
    _prepare(Path("data/raw"), force_quality=True)
