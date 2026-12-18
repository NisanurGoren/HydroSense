"""HydroSense deney sonuçlarını doğrular ve rapor grafiklerini üretir."""

import argparse
import hashlib
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import confusion_matrix

from src.metrics import score

MODELS = {"rf": "Random Forest", "knn": "KNN", "svm": "SVM", "mlp": "MLP"}
COLORS = {"A": "#28528B", "B": "#D57B25", "C": "#178477"}
METRICS = ("accuracy", "precision_macro", "recall_macro", "f1_macro", "recall_2")
CLASSES = ("Kaçak yok", "Zayıf kaçak", "Şiddetli kaçak")
LIMIT = -0.02
CONDITIONS = ["cooler", "valve", "accumulator"]


def read_csv(path: Path, columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, float_precision="round_trip")
    missing = set(columns) - set(frame)
    if missing:
        raise ValueError(f"{path}: eksik sütunlar: {', '.join(sorted(missing))}")
    return frame


def check_numbers(frame: pd.DataFrame, columns: list[str], source: str) -> None:
    for column in columns:
        if frame[column].dtype.kind not in "iuf" or not np.isfinite(frame[column]).all():
            raise ValueError(f"{source}: {column} sonlu sayılardan oluşmalı.")


def read_summary(root: Path, models: list[str], cv: bool) -> pd.DataFrame:
    path = root / ("cv_summary.csv" if cv else "test_summary.csv")
    scores = [m + "_mean" if cv else m for m in METRICS]
    other = (["fit_s_mean"] + [m + "_std" for m in (*METRICS, "fit_s")]
             if cv else ["fit_s"])
    columns = scores + other + ([] if cv else ["fold"])
    frame = read_csv(path, ["set", "model", *columns]).set_index(["set", "model"])
    expected = pd.MultiIndex.from_product([list(COLORS), models], names=["set", "model"])
    if not frame.index.is_unique or set(frame.index) != set(expected):
        raise ValueError(f"{path}: eksik, fazla veya yinelenen set-model çifti.")
    check_numbers(frame, columns, path.name)
    if (frame[scores + other] < 0).any().any() or (frame[scores] > 1).any().any():
        raise ValueError(f"{path}: geçersiz metrik, süre veya standart sapma.")
    if not cv and not frame["fold"].eq(-1).all():
        raise ValueError(f"{path}: tüm test satırlarında fold=-1 olmalı.")
    return frame.loc[expected]


def read_selection(root: Path, cv: pd.DataFrame) -> tuple[str, str]:
    choice = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    if not isinstance(choice, dict) or not isinstance(choice.get("params"), dict):
        raise ValueError("selection.json: seçim veya params geçersiz.")
    pair = choice.get("set"), choice.get("model")
    if not all(isinstance(v, str) for v in pair) or pair not in cv.index:
        raise ValueError("selection.json: seçilen set ve model özetlerde bulunamadı.")
    for key in ("f1_macro_mean", "recall_2_mean"):
        value = choice.get(key)
        if type(value) not in (float, int) or not 0 <= value <= 1:
            raise ValueError(f"selection.json: {key} geçersiz.")
        if not np.isclose(value, cv.at[pair, key], rtol=1e-9, atol=1e-12):
            raise ValueError(f"selection.json: {pair} için {key} cv_summary.csv ile uyuşmuyor.")
    return pair


def read_predictions(root: Path, key: str, model: str) -> pd.DataFrame:
    splits = read_csv(root / "splits.csv", ["cycle_id", "y", "group", "fold"])
    path = root / "predictions" / f"{key}_{model}_test.csv"
    pred = read_csv(path, ["cycle_id", "set", "model", "fold", "y_true", "y_pred"])
    for frame, source, labels in [(splits, "splits.csv", ["y"]),
                                  (pred, path.name, ["y_true", "y_pred"])]:
        ids = frame["cycle_id"]
        if ids.isna().any() or not ids.is_unique:
            raise ValueError(f"{source}: eksik veya yinelenen cycle_id.")
        check_numbers(frame, ["fold", *labels], source)
        if not frame[labels].isin([0, 1, 2]).all().all():
            raise ValueError(f"{source}: geçersiz sınıf etiketi.")
    if not (pred["set"].eq(key) & pred["model"].eq(model) & pred["fold"].eq(-1)).all():
        raise ValueError(f"{path}: set, model veya fold seçilen teste uymuyor.")
    truth = splits.loc[splits["fold"] == -1].set_index("cycle_id")["y"]
    if truth.empty or set(truth.index) != set(pred["cycle_id"]):
        raise ValueError(f"{path}: cycle_id değerleri bağımsız testle eşleşmiyor.")
    if not np.array_equal(truth.loc[pred["cycle_id"]].values, pred["y_true"].values):
        raise ValueError(f"{path}: gerçek etiketler splits.csv ile eşleşmiyor.")
    return pred


def attach_conditions(pred: pd.DataFrame, profile_path: Path, *,
                      split_root: Path | None = None) -> pd.DataFrame:
    if pred.empty:
        raise ValueError("Test tahmin tablosu boş.")
    if "fold" not in pred or not pred["fold"].eq(-1).fillna(False).all():
        raise ValueError("Tüm test tahminlerinde fold=-1 olmalı.")
    if "cycle_id" not in pred or pred["cycle_id"].isna().any() or not pred["cycle_id"].is_unique:
        raise ValueError("Test tahminlerinde eksik veya yinelenen cycle_id.")
    ids = pred["cycle_id"]
    check_numbers(pred, ["cycle_id"], "Test tahminleri")
    if (ids < 0).any() or (ids % 1 != 0).any():
        raise ValueError("cycle_id negatif olmayan tam sayı olmalı.")

    if not profile_path.is_file():
        raise FileNotFoundError(f"Eksik profil dosyası: {profile_path}")
    raw = profile_path.read_bytes()
    lines = raw.decode("utf-8").splitlines()
    if not lines or any(not line.strip() for line in lines):
        raise ValueError(f"{profile_path}: profil dosyası boş veya boş satır içeriyor.")
    if split_root is not None:
        cycles = read_csv(split_root / "splits.csv", ["cycle_id"])["cycle_id"]
        if not np.array_equal(np.sort(cycles), np.arange(len(lines))):
            raise ValueError("Profil satırları splits.csv içindeki cycle_id değerleriyle uyuşmuyor.")
        metadata = split_root / "split_metadata.json"
        if not metadata.is_file():
            raise FileNotFoundError(f"Profil doğrulaması için gerekli dosya bulunamadı: {metadata}")
        try:
            meta = json.loads(metadata.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{metadata}: geçerli UTF-8 JSON bekleniyor.") from exc
        if not isinstance(meta, dict) or "profile_sha256" not in meta:
            raise ValueError(f"{metadata}: profile_sha256 alanı eksik.")
        digest = meta["profile_sha256"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError(f"{metadata}: geçersiz profile_sha256 değeri.")
        if digest.lower() != hashlib.sha256(raw).hexdigest():
            raise ValueError(f"Profil dosyası {metadata} içindeki profile_sha256 ile uyuşmuyor.")
    try:
        values = np.loadtxt(lines, delimiter="\t", usecols=(0, 1, 3), ndmin=2, comments=None)
    except ValueError as exc:
        raise ValueError(f"{profile_path}: eksik veya geçersiz profil sütunu: {exc}") from exc
    if not np.isfinite(values).all():
        raise ValueError(f"{profile_path}: profil değerleri sonlu olmalı.")
    if (ids >= len(values)).any():
        raise ValueError("cycle_id profil satır aralığının dışında.")

    conditions = pd.DataFrame(values, columns=CONDITIONS).rename_axis("cycle_id")
    result = pred.join(conditions, on="cycle_id", how="left", validate="one_to_one")
    if len(result) != len(pred) or result[CONDITIONS].isna().any().any():
        raise ValueError("Test tahminleri ile profil bilgileri eksiksiz eşleşmedi.")
    return result


def matrix_values(pred: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    counts = confusion_matrix(pred["y_true"], pred["y_pred"], labels=[0, 1, 2])
    if counts.sum() != len(pred):
        raise ValueError("Matris toplamı test örneği sayısıyla eşleşmiyor.")
    totals = counts.sum(axis=1, keepdims=True)
    percentages = np.divide(100.0 * counts, totals, out=np.zeros((3, 3)), where=totals > 0)
    return counts, percentages


def condition_errors(pred: pd.DataFrame) -> pd.DataFrame:
    counts, _ = matrix_values(pred)
    severe = pred["y_true"].eq(2)
    flags = pd.DataFrame({
        "n_samples": 1,
        "n_errors": pred["y_true"].ne(pred["y_pred"]),
        "n_severe": severe,
        "severe_to_0": severe & pred["y_pred"].eq(0),
        "severe_to_1": severe & pred["y_pred"].eq(1),
    })
    expected = [len(pred), len(pred) - counts.trace(), counts[2].sum(), counts[2, 0], counts[2, 1]]
    tables = []
    for condition in CONDITIONS:
        totals = flags.groupby(pred[condition], observed=True).sum()
        if not np.array_equal(totals.sum(), expected):
            raise ValueError(f"{condition}: hata analizi toplamları test tahminleriyle uyuşmuyor.")
        totals.insert(2, "error_rate", totals["n_errors"] / totals["n_samples"])
        tables.append(totals)
    return pd.concat(tables, keys=CONDITIONS, names=["condition", "value"]).reset_index()


def read_deltas(root: Path, models: list[str], cv: pd.DataFrame,
                test: pd.DataFrame) -> pd.DataFrame:
    keys = ["model", "phase", "metric"]
    values = ["delta_b_a", "delta_c_b"]
    data = read_csv(root / "set_deltas.csv", [*keys, *values, "esik_ok"])
    metrics = ["f1_macro", "recall_2"]
    data = data.set_index(keys)
    expected = pd.MultiIndex.from_product([models, ["cv", "test"], metrics], names=keys)
    if not data.index.is_unique or set(data.index) != set(expected):
        raise ValueError("set_deltas.csv: model, aşama veya metrik satırları uyuşmuyor.")
    check_numbers(data, values, "set_deltas.csv")
    flags = data["esik_ok"]
    if (data[values].abs() > 1).any().any():
        raise ValueError("set_deltas.csv: metrik farkı [-1, 1] dışında.")
    for (model, phase, metric), row in data.iterrows():
        frame, column = (cv, metric + "_mean") if phase == "cv" else (test, metric)
        a, b, c = (float(frame.at[(key, model), column]) for key in ("A", "B", "C"))
        for name, difference in zip(values, (b - a, c - b)):
            if not np.isclose(row[name], difference, rtol=1e-9, atol=1e-12):
                raise ValueError(
                    f"set_deltas.csv: {model} {phase} {metric} için {name} özetle uyuşmuyor."
                )
    if not flags.isin([True, False]).all() or not flags.eq(data["delta_c_b"] >= LIMIT).all():
        raise ValueError("set_deltas.csv: esik_ok ile C−B farkı tutarsız.")
    return data.loc[expected]


def save(fig: Figure, path: Path) -> None:
    try:
        fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight")
    finally:
        fig.clear()


def plot_matrix(counts: np.ndarray, percentages: np.ndarray, key: str, model: str,
                out: Path) -> None:
    fig = Figure(figsize=(8, 6))
    ax = fig.subplots()
    ax.imshow(percentages, cmap="Blues", vmin=0, vmax=100)
    ax.set_title(f"Karmaşıklık Matrisi · Bağımsız test\n{key} seti · {MODELS[model]}",
                 fontsize=16, pad=16, linespacing=1.4)
    ax.set_xticks(range(3), CLASSES)
    ax.set_yticks(range(3), [f"{c}\n(n={n})" for c, n in zip(CLASSES, counts.sum(axis=1))])
    ax.tick_params(labelsize=11)
    ax.set_xlabel("Tahmin edilen sınıf", fontsize=12, labelpad=12)
    ax.set_ylabel("Gerçek sınıf", fontsize=12, labelpad=12)
    for (i, j), pct in np.ndenumerate(percentages):
        ax.text(j, i, f"{counts[i, j]}\n%{pct:.1f}".replace(".", ","), ha="center", va="center",
                fontsize=14, color="white" if pct >= 60 else "#142B46")
    save(fig, out / "confusion_matrix.png")


def plot_comparison(cv: pd.DataFrame, models: list[str], out: Path) -> None:
    fig = Figure(figsize=(10, 5.5))
    ax = fig.subplots()
    x = np.arange(len(models))
    for offset, (key, color) in enumerate(COLORS.items(), -1):
        rows = cv.loc[key].loc[models]
        ax.bar(x + offset * .25, rows["f1_macro_mean"], .23, color=color,
               yerr=rows["f1_macro_std"], capsize=4, label=f"Set {key}")
    ax.set_xticks(x, [MODELS[m] for m in models], fontsize=11)
    ax.set_ylabel("Makro F1", fontsize=12)
    top = (cv["f1_macro_mean"] + cv["f1_macro_std"]).max()
    ax.set_ylim(0, max(1, top * 1.08))
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.1f}".replace(".", ","))
    ax.tick_params(axis="y", labelsize=11)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE6ED")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Çapraz doğrulama · Ortalama ± standart sapma", fontsize=16, pad=16)
    ax.legend(ncols=3, loc="upper center", bbox_to_anchor=(.5, -.10), frameon=False, fontsize=11)
    save(fig, out / "macro_f1_comparison.png")


def plot_table(frame: pd.DataFrame, cv: bool, out: Path) -> None:
    headers = ["Set", "Model", "Doğruluk", "Makro\nkesinlik", "Makro\nduyarlılık",
               "Makro F1", "Şiddetli kaçak\nduyarlılığı"]
    rows = []
    for (key, model), row in frame.iterrows():
        values = [f"{row[m + '_mean']:.4f} ± {row[m + '_std']:.4f}" if cv
                  else f"{row[m]:.4f}" for m in METRICS]
        rows.append([key, MODELS[model], *(value.replace(".", ",") for value in values)])
    fig = Figure(figsize=(15, 1.5 + .48 * len(rows)))
    ax = fig.subplots()
    ax.set_axis_off()
    title = "Çapraz doğrulama · Ortalama ± standart sapma" if cv else "Bağımsız test"
    ax.set_title(title, fontsize=16, pad=16)
    table = ax.table(cellText=rows, colLabels=headers, cellLoc="center",
                     colWidths=[.055, .145, .16, .16, .16, .16, .16], bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if i == 0:
            cell.set_facecolor("#193751")
            cell.set_text_props(color="white", weight="bold", fontsize=12)
            cell.set_height(cell.get_height() * 1.6)
        else:
            cell.set_facecolor("#EDF3F8" if i % 2 else "#F8FAFC")
            if j == 0:
                cell.set_text_props(color=COLORS[rows[i - 1][0]], weight="bold")
    fig.draw_without_rendering()
    for i in range(1, len(rows)):
        if rows[i - 1][0] != rows[i][0]:
            y = table[i, 0].get_y()
            ax.plot([0, 1], [y, y], transform=ax.transAxes, color="#193751",
                    linewidth=.7, alpha=.55)
    save(fig, out / ("cv_results.png" if cv else "test_results.png"))


def report(counts: np.ndarray, deltas: pd.DataFrame) -> None:
    print(f"2→0 (kaçak yok): {counts[2, 0]}")
    print(f"2→1 (zayıf kaçak): {counts[2, 1]}")
    print("Set farkları (B−A / C−B), yakınlık eşiği C−B ≥ -0.02")
    for model, group in deltas.groupby(level="model", sort=False):
        decision = "yakın" if group["esik_ok"].all() else "yakın değil"
        print(f"{MODELS[model]}: {decision}")
        for phase in ("cv", "test"):
            rows = group.droplevel("model").loc[phase]
            pairs = [f"{metric} {r.delta_b_a:+.4f} / {r.delta_c_b:+.4f}"
                     for metric, r in rows.iterrows()]
            print(f"  {phase.upper()}  " + "    ".join(pairs))


def generate(root: Path, failed_model: str | None = None, profile_path: Path | None = None) -> None:
    if failed_model is not None and failed_model not in MODELS:
        raise ValueError("Geçersiz arızalı model adı.")
    models = [m for m in MODELS if m != failed_model]
    cv = read_summary(root, models, cv=True)
    test = read_summary(root, models, cv=False)
    key, model = read_selection(root, cv)
    pred = read_predictions(root, key, model)
    scores = score(pred["y_true"], pred["y_pred"])
    for metric in METRICS:
        if not np.isclose(scores[metric], test.at[(key, model), metric], rtol=1e-9, atol=1e-12):
            raise ValueError(f"test_summary.csv: {key} {model} için {metric} tahminlerle uyuşmuyor.")
    counts, percentages = matrix_values(pred)
    deltas = read_deltas(root, models, cv, test)
    errors = None
    default_profile = root.parent / "data" / "raw" / "profile.txt"
    if profile_path is not None or default_profile.is_file():
        errors = condition_errors(attach_conditions(pred, profile_path or default_profile,
                                                    split_root=root))
    else:
        warnings.warn(f"{default_profile} bulunamadı, condition_errors.csv üretilmedi.")

    out = root / "plots"
    out.mkdir(exist_ok=True)
    plot_matrix(counts, percentages, key, model, out)
    plot_comparison(cv, models, out)
    plot_table(cv, True, out)
    plot_table(test, False, out)
    if errors is not None:
        errors.to_csv(out / "condition_errors.csv", index=False, encoding="utf-8")
    report(counts, deltas)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--failed-model", choices=list(MODELS),
                        help="Belgelenmiş arıza nedeniyle üç setten çıkarılan model")
    args = parser.parse_args()
    try:
        generate(Path("artifacts"), args.failed_model, Path("data/raw/profile.txt"))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
