"""PRD §5 sözleşmesiyle sızıntısız CV ve bağımsız test eğitim döngüsü."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from src import classical, metrics

OUT = Path("artifacts")
METRICS = ("accuracy", "precision_macro", "recall_macro", "f1_macro", "recall_2")
RUN_COLUMNS = ["set", "model", "fold", *METRICS, "fit_s"]
PRED_COLUMNS = ["cycle_id", "set", "model", "fold", "y_true", "y_pred"]


def _join(features: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Anahtarları, değerleri ve grup ayrıklığını eğitimden önce doğrular."""
    for label, table in (("features", features), ("splits", splits)):
        if not isinstance(table, pd.DataFrame) or not table.columns.is_unique:
            raise ValueError(f"{label}: DataFrame ve tekil sütunlar gerekli.")
        if "cycle_id" not in table or table.empty:
            raise ValueError(f"{label}: cycle_id ve en az bir satır gerekli.")
        if any(t.kind not in "iuf" for t in table.dtypes):
            raise ValueError(f"{label}: yalnız sayısal değerler kabul edilir.")
        if not np.isfinite(table.to_numpy(dtype=float)).all():
            raise ValueError(f"{label}: eksik veya sonsuz değer.")
        ids = table.cycle_id
        if not ids.is_unique or (ids < 0).any() or (ids % 1 != 0).any():
            raise ValueError(f"{label}: cycle_id tekil, negatif olmayan tam sayı olmalı.")
    if set(splits.columns) != {"cycle_id", "y", "group", "fold"}:
        raise ValueError("splits: cycle_id,y,group,fold sütunları gerekli.")
    if len(features.columns) < 2 or {str(c).strip().lower() for c in features} & {
        "y", "group", "fold",
    }:
        raise ValueError("features: özellik eksik veya hedef/bölme sütunu içeriyor.")
    if set(features.cycle_id) != set(splits.cycle_id):
        raise ValueError("features ve splits cycle_id kümeleri eşleşmiyor.")
    if set(splits.y) != {0, 1, 2} or set(splits.fold) != set(range(-1, 5)):
        raise ValueError("Üç sınıf ve fold=-1,0,1,2,3,4 gerekli.")
    if (splits.group < 0).any() or (splits.group % 1 != 0).any():
        raise ValueError("group negatif olmayan tam sayı olmalı.")
    if (splits.groupby("group").fold.nunique() != 1).any():
        raise ValueError("Aynı grup birden fazla fold içinde: veri sızıntısı.")
    return splits.merge(features, on="cycle_id", validate="one_to_one").set_index("cycle_id")


def run(features: pd.DataFrame, splits: pd.DataFrame, name: str,
        set_id: str, phase: str) -> None:
    """Beş CV katını veya tek dış testi çalıştırıp ortak CSV dosyalarını yazar.

    Son testin bir kez çalıştırılması ve CV seçim kilidi src.main sorumluluğundadır.
    Özellikler features tablosundan, etiketler yalnız splits tablosundan alınır.
    """
    if set_id not in ("A", "B", "C") or phase not in ("cv", "test"):
        raise ValueError("set_id A/B/C, phase cv/test olmalı.")
    if name not in ("rf", "knn", "svm", "mlp"):
        raise ValueError(f"Bilinmeyen model: {name!r}.")
    joined = _join(features, splits)
    columns = [c for c in features.columns if c != "cycle_id"]
    X, y, folds = joined[columns], joined.y, joined.fold
    partitions = []
    for k in (range(5) if phase == "cv" else (-1,)):
        fit_mask = (folds >= 0) & (folds != k)
        eval_mask = folds == k
        if set(y[fit_mask]) != {0, 1, 2} or set(y[eval_mask]) != {0, 1, 2}:
            raise ValueError(f"fold={k}: eğitim ve değerlendirmede üç sınıf gerekli.")
        partitions.append((k, fit_mask, eval_mask))

    rows, predictions = [], []
    for k, fit_mask, eval_mask in partitions:
        estimator = classical.build(name)
        started = perf_counter()
        estimator.fit(X.loc[fit_mask], y.loc[fit_mask])
        fit_s = perf_counter() - started
        predicted = np.asarray(estimator.predict(X.loc[eval_mask]))
        if predicted.shape != (int(eval_mask.sum()),) or not np.isin(predicted, [0, 1, 2]).all():
            raise ValueError("Model tahminleri 0/1/2 sınıflarından oluşmalı.")
        scores = metrics.score(y.loc[eval_mask], predicted)
        if set(scores) != set(METRICS) or any(
            not np.isfinite(scores[m]) or not 0 <= scores[m] <= 1 for m in METRICS
        ):
            raise ValueError("score çıktısı ortak beş metrik sözleşmesine uymuyor.")
        rows.append(dict(set=set_id, model=name, fold=k, **scores, fit_s=fit_s))
        predictions.append(pd.DataFrame({
            "cycle_id": X.index[eval_mask].to_numpy(dtype=int),
            "set": set_id, "model": name, "fold": k,
            "y_true": y.loc[eval_mask].to_numpy(dtype=int),
            "y_pred": predicted.astype(int),
        }, columns=PRED_COLUMNS))

    # Eğitim veya skor hatası önceki deney dosyalarının üzerine yazmaz.
    OUT.mkdir(parents=True, exist_ok=True)
    filename = f"{set_id}_{name}_{phase}.csv"
    with TemporaryDirectory(dir=OUT) as folder:
        stage = Path(folder)
        pd.DataFrame(rows, columns=RUN_COLUMNS).to_csv(stage / "runs.csv", index=False, encoding="utf-8")
        pd.concat(predictions, ignore_index=True).to_csv(stage / "predictions.csv", index=False, encoding="utf-8")
        for kind in ("runs", "predictions"):
            (OUT / kind).mkdir(exist_ok=True)
            (stage / f"{kind}.csv").replace(OUT / kind / filename)
