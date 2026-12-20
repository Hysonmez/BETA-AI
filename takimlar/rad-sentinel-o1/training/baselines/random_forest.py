"""Tek iş parçacığında tekrarlanabilir ağaç topluluğu."""

from sklearn.ensemble import RandomForestClassifier


def build_random_forest(random_state: int = 42) -> RandomForestClassifier:
    """Eğitimde örnekleme ve özellik seçimi için seed sabittir."""
    return RandomForestClassifier(
        n_estimators=100, max_features="sqrt", random_state=random_state, n_jobs=1
    )
