"""HydroSense için ortak sınıflandırma metrikleri."""

from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def score(y_true, y_pred) -> dict[str, float]:
    """Üç sınıfın makro metriklerini, doğruluğu ve şiddetli kaçak duyarlılığını döndürür."""
    labels = [0, 1, 2]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    _, recalls, _, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "recall_2": float(recalls[2]),
    }
