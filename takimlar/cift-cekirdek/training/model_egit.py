# Sessiz Hayatlar
# Cift Cekirdek Takimi
# Manisa Bilim ve Sanat Merkezi
# T3 Gemstone Challenge Edge AI
# Model Egitim Kodu

from pathlib import Path
import numpy as np
import librosa
import tensorflow_hub as hub
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "training" / "veri"
MODEL_DIR = ROOT / "model"

model = hub.load(str(MODEL_DIR / "yamnet"))

X, y = [], []

for label, folder in [(1, "alarm"), (0, "normal")]:

    for p in sorted((DATA_DIR / folder).iterdir()):

        if p.suffix.lower() not in {
            ".wav", ".mp3", ".ogg", ".flac", ".m4a"
        }:
            continue

        try:
            audio, _ = librosa.load(
                str(p),
                sr=16000,
                mono=True,
                duration=60
            )

            if not len(audio):
                continue

            _, emb, _ = model(audio.astype(np.float32))

            X.append(emb.numpy())
            y.append(label)

            print("OK:", folder, p.name, flush=True)

        except Exception as e:
            print("ATLANDI:", p.name, e, flush=True)

if min(y.count(0), y.count(1)) < 4:
    raise SystemExit(
        "Her sinifta en az 4 okunabilir farkli kayit gerekli."
    )

train, test = train_test_split(
    np.arange(len(y)),
    test_size=0.25,
    stratify=y,
    random_state=42
)


def fit(indices):

    features = np.concatenate(
        [X[i] for i in indices]
    )

    labels = np.concatenate(
        [np.full(len(X[i]), y[i]) for i in indices]
    )

    weights = np.concatenate(
        [np.full(len(X[i]), 1 / len(X[i])) for i in indices]
    )

    weights *= len(weights) / weights.sum()

    return LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ).fit(
        features,
        labels,
        sample_weight=weights
    )


clf = fit(train)

pred = [
    int(clf.predict_proba(X[i])[:, 1].mean() >= 0.5)
    for i in test
]

print("\nSessiz Hayatlar - Kayit Bazinda Test Sonuclari")

print(
    classification_report(
        [y[i] for i in test],
        pred,
        labels=[0, 1],
        target_names=["Normal", "Alarm"],
        zero_division=0
    )
)

joblib.dump(clf, MODEL_DIR / "alarm_model.pkl")

print("Model kaydedildi: alarm_model.pkl")
