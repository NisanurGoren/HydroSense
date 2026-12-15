"""HydroSense veri hazırlama şekillerini kayıtlı analizlerden üretir."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
DATA = OUT.parents[1] / "artifacts"
BLUE, TEAL, RUST = "#214D77", "#08796F", "#AF471D"
COLORS = [BLUE, TEAL, RUST]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                     "text.color": "#17324A", "axes.labelcolor": "#17324A",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.edgecolor": "#ADBDCA",
                     "axes.titleweight": "bold", "axes.titlepad": 16})


def pct(x: float) -> str:
    """Yüzdeyi Türkçe ondalık ayırıcıyla biçimlendirir."""
    return f"%{x:.2f}".replace(".", ",")


def axes(title: str, label: str, height: float = 3.4) -> plt.Axes:
    """Ortak görsel düzeni uygular."""
    _, ax = plt.subplots(figsize=(9, height), layout="constrained")
    ax.set_title(title, loc="left")
    ax.set_xlabel(label)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DFE7EE")
    ax.tick_params(length=0, pad=7)
    return ax


def save(ax: plt.Axes, name: str) -> None:
    """Beyaz zeminli baskı dosyası kaydeder."""
    ax.figure.savefig(OUT / f"{name}.png", dpi=300, facecolor="white")
    plt.close(ax.figure)


def main() -> None:
    """Özetleri döngü kayıtlarıyla karşılaştırır ve beş şekli oluşturur."""
    classes = pd.read_csv(DATA / "classes.csv").sort_values("y")
    splits = pd.read_csv(DATA / "splits.csv")
    summary = pd.read_csv(DATA / "fold_summary.csv")
    quality = pd.read_csv(DATA / "data_quality.csv")
    groups = pd.read_csv(DATA / "groups.csv")
    meta = json.loads((DATA / "split_metadata.json").read_text(encoding="utf-8"))
    assert splits.cycle_id.tolist() == list(range(meta["total"]))
    assert splits.groupby("group").fold.nunique().max() == 1
    assert splits.groupby("group").size().to_dict() == groups.set_index("group")["size"].to_dict()
    assert splits.y.value_counts().to_dict() == classes.set_index("y")["count"].to_dict()
    assert np.allclose(classes.percentage, classes["count"] * 100 / len(splits))
    assert np.allclose(quality.outside_pct, quality.outside_count * 100 / (quality.rows * quality.cols))
    for row in summary.itertuples():
        mask = splits.fold == row.fold
        part = splits[(~mask & (splits.fold >= 0)) if row.subset == "train" else mask]
        assert len(part) == row.count and part.group.nunique() == row.groups
        for k in range(3):
            n = int((part.y == k).sum())
            assert n == getattr(row, f"class_{k}")
            assert np.isclose(100 * n / len(part), getattr(row, f"pct_{k}"))
    print("Ölçüm:", (quality.rows * quality.cols).sum(), "Eksik/sonsuz:",
          quality.missing.sum(), quality.infinite.sum())
    print(pd.crosstab(splits.fold == -1, splits.y))

    dev = splits.fold >= 0
    sizes = [int(dev.sum()), int((~dev).sum())]
    assert sizes == [meta["development"], meta["test"]]
    for name, title, labels, counts, colors in [
        ("sinif_dagilimi", "Pompa iç kaçağı sınıfları", classes.label, classes["count"], COLORS),
        ("veri_bolmeleri", "Dış bölmede döngü sayıları", ["Geliştirme", "Bağımsız test"], sizes, [BLUE, TEAL]),
    ]:
        ax = axes(title, "Döngü sayısı")
        bars = ax.barh(labels, counts, color=colors, height=.55)
        ax.bar_label(bars, labels=[f"{n}  ({pct(n * 100 / len(splits))})" for n in counts], padding=6)
        ax.set_xlim(0, max(counts) * 1.42)
        ax.invert_yaxis()
        save(ax, name)

    val = summary[summary.subset == "validation"].sort_values("fold")
    ax = axes("İç doğrulama katlarında sınıf bileşimi", "Kat içindeki pay (%)", 4.8)
    left = np.zeros(len(val))
    for k, color in enumerate(COLORS):
        widths = val[f"pct_{k}"].to_numpy()
        bars = ax.barh(val.fold, widths, left=left, height=.68, color=color, label=classes.label.iloc[k])
        ax.bar_label(bars, labels=[pct(x) for x in widths], label_type="center", color="white", fontsize=11)
        left += widths
    ax.set_yticks(val.fold, [f"Kat {r.fold}  (n={r.count})" for r in val.itertuples()])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncol=3, frameon=False)
    save(ax, "fold_dagilimi")

    q = quality.sort_values("outside_pct", ascending=False, kind="stable")
    ax = axes("Kanal bazında IQR sınırları dışındaki ölçümler", "Kanal ölçümleri içindeki pay (%)", 7.6)
    bars = ax.barh(q.channel, q.outside_pct, color=TEAL, height=.63)
    ax.bar_label(bars, labels=[pct(v) for v in q.outside_pct], padding=5, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, 30)
    save(ax, "iqr_analizi")

    freq = groups["size"].value_counts().sort_index()
    ax = axes("Ardışık deney gruplarının büyüklük dağılımı", "Grup sayısı", 4.3)
    bars = ax.barh([f"{x} döngü" for x in freq.index], freq, height=.62, color=BLUE)
    ax.bar_label(bars, labels=[f"{n}  ({pct(100*n/len(groups))})" for n in freq], padding=6)
    ax.set_xlim(0, freq.max() * 1.35)
    ax.invert_yaxis()
    save(ax, "grup_buyuklukleri")


if __name__ == "__main__":
    main()
