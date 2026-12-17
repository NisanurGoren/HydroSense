"""SVM ve MLP modellerini ölçeklendirme adımıyla oluşturur."""

from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build(name: str) -> Pipeline:
    """Seçilen model için eğitilmemiş bir Pipeline döndürür."""
    if name == "svm":
        model = SVC(kernel="rbf", C=1, gamma="scale")
    elif name == "mlp":
        model = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            max_iter=400,
            early_stopping=False,
            random_state=42,
        )
    else:
        raise ValueError(f"Desteklenmeyen model adı: {name!r}. Geçerli seçenekler: svm, mlp.")

    return Pipeline([("scaler", StandardScaler()), ("model", model)])
