"""Bir ses dosyasını Perch v2 (öğretmen) ile çevrimdışı sınıflandırır. Yalnız PC/eğitim içindir."""

import argparse
import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import soundfile as sf
import tensorflow as tf
from scipy.signal import resample_poly

from modeli_hazirla import VARSAYILAN_MODEL

ORNEKLEME_HIZI = 32_000
PENCERE_SANIYE = 5
PENCERE_ORNEK = ORNEKLEME_HIZI * PENCERE_SANIYE


@dataclass(frozen=True)
class PencereSonucu:
    baslangic_sn: float
    bitis_sn: float
    gecikme_ms: float
    tahminler: list[tuple[str, float]]


class Perch:
    def __init__(self, model_dizini: Path, is_parcacigi: int = 4):
        model_dizini = model_dizini.expanduser()
        if not (model_dizini / "saved_model.pb").is_file():
            raise ValueError(f"Model bulunamadı: {model_dizini}. Önce training/ogretmen/modeli_hazirla.py betiğini çalıştırın.")
        tf.config.set_visible_devices([], "GPU")
        tf.config.threading.set_intra_op_parallelism_threads(is_parcacigi)
        tf.config.threading.set_inter_op_parallelism_threads(1)
        self.model = tf.saved_model.load(str(model_dizini))
        self.cikarim = self.model.signatures["serving_default"]
        with (model_dizini / "assets" / "labels.csv").open(newline="", encoding="utf-8") as dosya:
            satirlar = csv.reader(dosya)
            next(satirlar)
            self.siniflar = [satir[0] for satir in satirlar]

    @staticmethod
    def normalle(mono: np.ndarray) -> np.ndarray | None:
        """Ortalamayı çıkarır, tepe genliği 0,25'e getirir; sessiz pencere için None."""
        mono = mono - mono.mean()
        tepe = np.max(np.abs(mono))
        if tepe == 0:
            return None
        return (mono * (np.float32(0.25) / tepe)).astype(np.float32)

    def logitler(self, pencereler: np.ndarray, parti: int = 32) -> np.ndarray:
        """[N, 160000] 32 kHz pencereler → [N, sınıf] ham logit (normalleştirme burada yapılır).
        Sessiz pencerelerin satırı NaN olur."""
        cikti = np.full((len(pencereler), len(self.siniflar)), np.nan, dtype=np.float32)
        normal = [(i, self.normalle(p)) for i, p in enumerate(pencereler)]
        normal = [(i, p) for i, p in normal if p is not None]
        for b in range(0, len(normal), parti):
            grup = normal[b:b + parti]
            x = tf.convert_to_tensor(np.stack([p for _, p in grup]))
            cikti[[i for i, _ in grup]] = self.cikarim(inputs=x)["label"].numpy()
        return cikti

    def ses_dosyasini_isle(self, yol: Path) -> Iterator[PencereSonucu]:
        with sf.SoundFile(yol) as ses:
            if not ses.frames:
                raise ValueError(f"Ses dosyası boş: {yol}")
            kaynak_hiz = ses.samplerate
            bolen = math.gcd(ORNEKLEME_HIZI, kaynak_hiz)
            konum = 0
            for parca in ses.blocks(blocksize=PENCERE_SANIYE * kaynak_hiz, dtype="float32", always_2d=True):
                baslangic = konum / kaynak_hiz
                konum += len(parca)
                mono = parca.mean(axis=1)
                if kaynak_hiz != ORNEKLEME_HIZI:
                    mono = resample_poly(mono, ORNEKLEME_HIZI // bolen, kaynak_hiz // bolen)
                eksik = PENCERE_ORNEK - len(mono)
                if eksik > 0:
                    mono = np.pad(mono, (eksik // 2, eksik - eksik // 2))
                mono = self.normalle(mono)
                if mono is None:
                    yield PencereSonucu(baslangic, konum / kaynak_hiz, 0.0, [])
                    continue

                baslama = time.perf_counter()
                logitler = self.cikarim(inputs=tf.convert_to_tensor(mono[None, :]))["label"].numpy()[0]
                gecikme = (time.perf_counter() - baslama) * 1000
                if len(self.siniflar) != logitler.size or not np.isfinite(logitler).all():
                    raise ValueError("Model, sınıf listesiyle uyumlu ve sonlu skorlar üretmedi")
                agirliklar = np.exp(logitler - logitler.max())
                skorlar = agirliklar / agirliklar.sum()
                sirali = np.argsort(skorlar)[-3:][::-1]
                tahminler = [(self.siniflar[i], float(skorlar[i])) for i in sirali]
                yield PencereSonucu(baslangic, konum / kaynak_hiz, gecikme, tahminler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ses", type=Path, help="MP3, WAV veya FLAC dosyası")
    parser.add_argument("--model", type=Path, default=VARSAYILAN_MODEL)
    parser.add_argument("--is-parcacigi", type=int, default=4)
    secenekler = parser.parse_args()
    if secenekler.is_parcacigi < 1:
        parser.error("--is-parcacigi pozitif olmalı")
    try:
        model = Perch(secenekler.model, secenekler.is_parcacigi)
        for sonuc in model.ses_dosyasini_isle(secenekler.ses):
            adaylar = ", ".join(f"{ad} %{skor * 100:.2f}" for ad, skor in sonuc.tahminler)
            aralik = f"{sonuc.baslangic_sn:.2f}–{sonuc.bitis_sn:.2f} s"
            print(f"{aralik} | {adaylar or 'Sessiz pencere'} | {sonuc.gecikme_ms:.1f} ms", flush=True)
    except (OSError, ValueError, sf.LibsndfileError) as hata:
        parser.exit(1, f"Ses işlenemedi: {hata}\n")


if __name__ == "__main__":
    main()
