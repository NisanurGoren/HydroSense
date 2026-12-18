"""Işıl'ın sabit RF/KNN modelleri ve ortak model oluşturma girişi."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build(name: str):
    """Her çağrıda yeni, eğitilmemiş bir estimator döndürür."""
    if name == "rf":
        return RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=1)
    if name == "knn":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5)),
        ])
    if name in ("svm", "mlp"):
        from src import neural

        return neural.build(name)
    raise ValueError(f"Bilinmeyen model: {name!r}. Seçenekler: rf, knn, svm, mlp.")
