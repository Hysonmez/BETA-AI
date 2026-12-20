import argparse
import json
from pathlib import Path

import numpy as np
import librosa
import joblib
import tensorflow_hub as hub
from sklearn.metrics import f1_score

parser = argparse.ArgumentParser()
parser.add_argument("--test-seti", required=True)
parser.add_argument("--sonuc", required=True)
args = parser.parse_args()

ROOT = Path(__file__).resolve().parents[1]

yamnet = hub.load(str(ROOT / "model" / "yamnet"))
classifier = joblib.load(ROOT / "model" / "alarm_model.pkl")

test_dir = Path(args.test_seti)

y_true = []
y_pred = []

extensions = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

for label, folder in [(1, "alarm"), (0, "normal")]:
    files = sorted(
        p for p in (test_dir / folder).iterdir()
        if p.suffix.lower() in extensions
    )

    if not files:
        raise RuntimeError(f"Test kaydi bulunamadi: {folder}")

    for path in files:
        audio, _ = librosa.load(
            str(path),
            sr=16000,
            mono=True,
            duration=60
        )

        if len(audio) == 0:
            raise RuntimeError(f"Bos ses dosyasi: {path}")

        _, embeddings, _ = yamnet(
            audio.astype(np.float32)
        )

        probability = float(
            classifier.predict_proba(
                embeddings.numpy()
            )[:, 1].mean()
        )

        prediction = int(probability >= 0.5)

        y_true.append(label)
        y_pred.append(prediction)

        print(
            path.name,
            "Gercek:", label,
            "Tahmin:", prediction,
            "Olasilik:", round(probability, 4),
            flush=True
        )

score = float(
    f1_score(y_true, y_pred, zero_division=0)
)

result = {
    "metrik_adi": "F1",
    "metrik_degeri": score
}

output = Path(args.sonuc)
output.parent.mkdir(parents=True, exist_ok=True)

output.write_text(
    json.dumps(result, indent=2),
    encoding="utf-8"
)

print("Test kaydi:", len(y_true))
print("F1 skoru:", score)
print("Sonuc kaydedildi:", output)
