"""PRD §5 sözleşmesiyle sızıntısız CV ve bağımsız test eğitim döngüsü."""

import json
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from src import classical, metrics

OUT = Path("artifacts")
METRICS = ("accuracy", "precision_macro", "recall_macro", "f1_macro", "recall_2")
RUN_COLUMNS = ["set", "model", "fold", *METRICS, "fit_s"]
PRED_COLUMNS = ["cycle_id", "set", "model", "fold", "y_true", "y_pred"]
MODELS = ("rf", "knn", "svm", "mlp")
SETS = {"A": (17, 68), "B": (17, 93), "C": (4, 29)}
SUMMARY_COLUMNS = ["set", "model", *[
    f"{metric}_{suffix}" for metric in (*METRICS, "fit_s") for suffix in ("mean", "std")]]
DELTA_COLUMNS = ["phase", "model", "metric", "delta_b_a", "delta_c_b", "esik_ok"]


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, float_precision="round_trip")
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: sonuç dosyası eksik veya bozuk.") from exc


def _read_run(set_id: str, name: str, phase: str) -> pd.DataFrame:
    path = OUT / "runs" / f"{set_id}_{name}_{phase}.csv"
    table = _read_csv(path)
    expected = set(range(5)) if phase == "cv" else {-1}
    if (list(table) != RUN_COLUMNS or len(table) != len(expected)
            or not table["set"].eq(set_id).all() or not table.model.eq(name).all()):
        raise ValueError(f"{path}: şema, set/model veya satır sayısı hatalı.")
    numeric = table[["fold", *METRICS, "fit_s"]]
    if (any(t.kind not in "iuf" for t in numeric.dtypes)
            or not np.isfinite(numeric.to_numpy(dtype=float)).all()
            or set(table.fold) != expected
            or not table[list(METRICS)].ge(0).all().all()
            or not table[list(METRICS)].le(1).all().all()
            or (table.fit_s < 0).any()):
        raise ValueError(f"{path}: {phase} katları veya metrik/süre geçersiz.")
    return table.sort_values("fold")


def _read_summary(phase: str) -> pd.DataFrame:
    path = OUT / f"{phase}_summary.csv"
    table = _read_csv(path)
    columns = SUMMARY_COLUMNS if phase == "cv" else RUN_COLUMNS
    if list(table) != columns or len(table) != len(SETS) * len(MODELS):
        raise ValueError(f"{path}: özet şeması veya deney sayısı hatalı.")
    expected = {(s, m) for s in SETS for m in MODELS}
    if set(zip(table["set"], table.model)) != expected:
        raise ValueError(f"{path}: eksik, tekrarlı veya geçersiz set/model.")
    numeric = table.iloc[:, 2:]
    if (any(t.kind not in "iuf" for t in numeric.dtypes)
            or not np.isfinite(numeric.to_numpy(dtype=float)).all()):
        raise ValueError(f"{path}: sayısal ve sonlu özet değerleri gerekli.")
    if phase == "cv":
        metric_columns = [f"{m}_mean" for m in METRICS]
        nonnegative = [f"{m}_std" for m in (*METRICS, "fit_s")] + ["fit_s_mean"]
    else:
        metric_columns, nonnegative = list(METRICS), ["fit_s"]
        if not table.fold.eq(-1).all():
            raise ValueError(f"{path}: test fold=-1 olmalı.")
    if (not table[metric_columns].ge(0).all().all()
            or not table[metric_columns].le(1).all().all()
            or not table[nonnegative].ge(0).all().all()):
        raise ValueError(f"{path}: metrik veya süre sınırları geçersiz.")
    return table.set_index(["set", "model"])


def deltas() -> None:
    """CV ortalamaları ve dış testten B−A/C−B farklarını 16 satırda yazar."""
    rows = []
    for phase in ("cv", "test"):
        table = _read_summary(phase)
        for name in MODELS:
            for metric in ("f1_macro", "recall_2"):
                column = f"{metric}_mean" if phase == "cv" else metric
                # Ondalık sınırda 0.70−0.72'nin ikili float hatası bayrağı bozmasın.
                a, b, c = [Decimal(str(table.loc[(s, name), column])) for s in SETS]
                rows.append(dict(phase=phase, model=name, metric=metric,
                                 delta_b_a=float(b - a), delta_c_b=float(c - b),
                                 esik_ok=int(c - b >= Decimal("-0.02"))))
    with TemporaryDirectory(dir=OUT) as folder:
        path = Path(folder) / "set_deltas.csv"
        pd.DataFrame(rows, columns=DELTA_COLUMNS).to_csv(path, index=False, encoding="utf-8")
        path.replace(OUT / path.name)


def summarize() -> None:
    """12 dış test sonucunu toplar, ardından deltas() çağrısını yürütür."""
    summary = pd.concat([_read_run(s, m, "test") for s in SETS for m in MODELS], ignore_index=True)
    _read_summary("cv")  # Geçersiz CV özetiyle test özetini yayımlama.
    targets = [OUT / "test_summary.csv", OUT / "set_deltas.csv"]
    previous = {p: p.read_bytes() if p.exists() else None for p in targets}
    with TemporaryDirectory(dir=OUT) as folder:
        path = Path(folder) / "test_summary.csv"
        summary.to_csv(path, index=False, encoding="utf-8")
        try:
            path.replace(targets[0])
            deltas()
        except Exception:
            for target, content in previous.items():
                if content is None:
                    target.unlink(missing_ok=True)
                else:
                    target.write_bytes(content)
            raise


def _params(value):
    """Pipeline dahil sabit estimator ayarlarını JSON için kayıpsız açar."""
    if isinstance(value, BaseEstimator):
        return {"class": f"{type(value).__module__}.{type(value).__name__}",
                "params": _params(value.get_params(deep=False))}
    if isinstance(value, dict):
        return {key: _params(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_params(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def select() -> None:
    """12 tam CV deneyini özetler ve yalnız CV puanlarıyla adayı seçer.

    Eksik tek dosya model çıkarma istisnasını başlatmaz. Tüm doğrulamalar
    bitmeden önceki özet veya seçim dosyalarının üzerine yazılmaz.
    """
    summaries = []
    for set_id in SETS:
        for name in MODELS:
            table = _read_run(set_id, name, "cv")
            row = {"set": set_id, "model": name}
            for metric in (*METRICS, "fit_s"):
                row[f"{metric}_mean"] = float(table[metric].mean())
                row[f"{metric}_std"] = float(table[metric].std(ddof=1))
            summaries.append(row)

    summary = pd.DataFrame(summaries)
    # Azalan F1/recall; artan kanal sayısı, set adı ve model adı.
    ranked = summary.assign(channels=summary["set"].map(lambda s: SETS[s][0])).sort_values(
        ["f1_macro_mean", "recall_2_mean", "channels", "set", "model"],
        ascending=[False, False, True, True, True],
    )
    winner = ranked.iloc[0]
    configurations = {f"{s}_{m}": _params(classical.build(m)) for s in SETS for m in MODELS}
    selection = {
        "set": winner["set"], "model": winner["model"],
        "f1_macro_mean": float(winner.f1_macro_mean),
        "recall_2_mean": float(winner.recall_2_mean),
        "params": {
            "configurations": configurations,
            "sets": {s: {"channels": n, "features": p} for s, (n, p) in SETS.items()},
            "selection_order": ["f1_macro_mean desc", "recall_2_mean desc", "channels asc",
                                "set asc", "model asc"],
        },
    }
    with TemporaryDirectory(dir=OUT) as folder:
        stage = Path(folder)
        summary.to_csv(stage / "cv_summary.csv", index=False, encoding="utf-8")
        (stage / "selection.json").write_text(
            json.dumps(selection, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        for filename in ("cv_summary.csv", "selection.json"):
            (stage / filename).replace(OUT / filename)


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
