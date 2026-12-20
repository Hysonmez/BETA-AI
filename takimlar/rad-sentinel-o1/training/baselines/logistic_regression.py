"""Önceden ölçeklenmiş 66 değer üzerinde çok sınıflı doğrusal karşılaştırma."""

from sklearn.linear_model import LogisticRegression


def build_logistic_regression() -> LogisticRegression:
    """Yeni, eğitilmemiş bir sınıflandırıcı döndürür."""
    return LogisticRegression(solver="lbfgs", C=1.0, max_iter=2000, tol=1e-6)
