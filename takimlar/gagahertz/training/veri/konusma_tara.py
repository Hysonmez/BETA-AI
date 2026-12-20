#!/usr/bin/env python3
"""Perch'ten bağımsız iki algılayıcıyla konuşma taraması (elle dinlemenin yerine GEÇMEZ; ön eleme). Yalnız PC.

Silero VAD (MIT): 32 ms'lik parçaların en yüksek konuşma olasılığı ve > 0,5 olan toplam süre.
YAMNet (Apache-2.0, AudioSet): insan sesi sınıflarının (konuşma, fısıltı, gülme, kalabalık) kareler üstü tepe skoru.
İkisi birden konuşma bulursa (silero_sn >= 0,1 ve yamnet_tepe >= 0,5) klip konusma_otomatik.csv'ye EKLENİR
(--ele); test_seti_yap.py bu klipleri almaz. Yerine gelenler de taransın diye yeni klip çıkmayana dek yinelenir.
Çıktı: klip,silero_tepe,silero_sn,yamnet_tepe,yamnet_sinif,yamnet_ilk (en baskın sınıf)

Örnek: $py training/veri/konusma_tara.py --silero silero_vad.onnx --yamnet yamnet/ --cikti konusma_tarama.csv DIZIN...
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from onisleme import wav_oku  # noqa: E402

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
INSAN = {"Speech", "Child speech, kid speaking", "Conversation", "Narration, monologue", "Babbling",
         "Speech synthesizer", "Shout", "Bellow", "Yell", "Children shouting", "Screaming", "Whispering", "Laughter",
         "Baby laughter", "Giggle", "Chuckle, chortle", "Crying, sobbing", "Singing", "Child singing", "Humming",
         "Crowd", "Hubbub, speech noise, speech babble", "Children playing", "Chatter"}


def silero(oturum, x):
    """16 kHz ses → 512 örneklik parçaların konuşma olasılıkları (64 örnek bağlamla)."""
    durum, baglam, cikti = np.zeros((2, 1, 128), np.float32), np.zeros(64, np.float32), []
    for i in range(0, len(x) - 511, 512):
        parca = np.concatenate([baglam, x[i:i + 512]])[None]
        o, durum = oturum.run(None, {"input": parca, "state": durum, "sr": np.array(16000, np.int64)})
        baglam = parca[0, -64:]
        cikti.append(float(o[0, 0]))
    return np.array(cikti)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--silero", required=True)
    p.add_argument("--yamnet", required=True, help="YAMNet SavedModel dizini")
    p.add_argument("--cikti", required=True)
    p.add_argument("--ele", help="ikisinin de konuşma bulduğu klipleri bu CSV'ye ekle")
    p.add_argument("dizin", nargs="+")
    a = p.parse_args()
    import onnxruntime as ort
    import tensorflow as tf
    s = ort.InferenceSession(a.silero, providers=["CPUExecutionProvider"])
    y = tf.saved_model.load(a.yamnet)
    with open(Path(a.yamnet) / "assets/yamnet_class_map.csv") as f:
        ad = [r["display_name"] for r in csv.DictReader(f)]
    insan = [i for i, n in enumerate(ad) if n in INSAN]
    satir = []
    for dosya in [d for k in a.dizin for d in sorted(Path(k).glob("*.wav"))]:
        x = resample_poly(wav_oku(dosya), 1, 2).astype(np.float32)
        x = x / max(1e-4, float(np.abs(x).max())) * 0.7        # uzak/kısık konuşma için tepe eşitleme
        v = silero(s, x)
        skor = y(x)[0].numpy()
        en = max(insan, key=lambda i: skor[:, i].max())
        satir.append({"klip": dosya.stem, "silero_tepe": f"{v.max():.3f}", "silero_sn": f"{(v > 0.5).sum() * 0.032:.2f}",
                      "yamnet_tepe": f"{skor[:, en].max():.3f}", "yamnet_sinif": ad[en],
                      "yamnet_ilk": ad[int(skor.mean(0).argmax())]})
    with open(a.cikti, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(satir[0]))
        w.writeheader()
        w.writerows(satir)
    print(f"{len(satir)} klip → {a.cikti}")
    if a.ele:
        yol, var = Path(a.ele), []
        if yol.exists():
            with open(yol, encoding="utf-8") as f:
                var = list(csv.DictReader(f))
        adlar = {r["klip"] for r in var}
        yeni = [r for r in satir if float(r["silero_sn"]) >= 0.1 and float(r["yamnet_tepe"]) >= 0.5 and r["klip"] not in adlar]
        with open(yol, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(satir[0]))
            w.writeheader()
            w.writerows(var + yeni)
        print(f"yeni konuşma: {len(yeni)}")


if __name__ == "__main__":
    main()
