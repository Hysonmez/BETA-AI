"""Tüm betiklerin ortak ayarları: sınıflar, giriş boyutu, dosya okuma, ön işleme."""
from pathlib import Path
import cv2
import numpy as np

GENISLIK, YUKSEKLIK = 640, 384  # model girişi (32'nin katı olmalı)
SINIFLAR = ["arka_plan", "bina", "yol", "agac", "alcak_bitki", "arac", "insan"]
GUVENLI = [4]                   # iniş için yalnızca alçak bitki örtüsü
BOS = 255                       # tanınmayan etiket; eğitim ve ölçümde yok sayılır
# Ekrandaki renkler (BGR): güvenli yeşil, yol sarı, gerisi kırmızı
EKRAN_RENK = np.array([[0, 0, 200], [0, 0, 200], [0, 200, 255], [0, 0, 200],
                       [0, 200, 0], [0, 0, 200], [0, 0, 200]], np.uint8)

# UAVid'in resmî etiket renkleri (RGB) -> bizim sınıf numaramız
RENK_SINIF = {(0, 0, 0): 0, (128, 0, 0): 1, (128, 64, 128): 2, (0, 128, 0): 3,
              (128, 128, 0): 4, (192, 0, 192): 5, (64, 0, 128): 5, (64, 64, 0): 6}

ORT = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def oku(yol, bayrak=cv2.IMREAD_COLOR):
    """cv2.imread Windows'ta Türkçe karakterli yolları açamaz; bu açar."""
    g = cv2.imdecode(np.fromfile(str(yol), np.uint8), bayrak)
    if g is None:
        raise RuntimeError(f"Görüntü okunamadı: {yol}")
    return g


def yaz(yol, g):
    Path(yol).parent.mkdir(parents=True, exist_ok=True)
    tamam, veri = cv2.imencode(Path(yol).suffix, g)
    if not tamam:
        raise RuntimeError(f"Yazılamadı: {yol}")
    veri.tofile(str(yol))


def on_isle(bgr):
    """BGR uint8 görüntü -> 1x3xHxW float32 model girişi."""
    if bgr.shape[:2] != (YUKSEKLIK, GENISLIK):
        bgr = cv2.resize(bgr, (GENISLIK, YUKSEKLIK), interpolation=cv2.INTER_AREA)
    x = (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - ORT) / STD
    return x.transpose(2, 0, 1)[None]


def karisiklik(gercek, tahmin):
    n = len(SINIFLAR)
    m = gercek != BOS
    return np.bincount(n * gercek[m].astype(np.int64) + tahmin[m], minlength=n * n).reshape(n, n)


def metrikler(k):
    kesisim = np.diag(k).astype(float)
    birlesim = k.sum(0) + k.sum(1) - np.diag(k)
    iou = np.where(birlesim > 0, kesisim / np.maximum(birlesim, 1), np.nan)
    tehlikeli = [i for i in range(len(SINIFLAR)) if i not in GUVENLI]
    # "Güvenli" denen piksellerin yüzde kaçı aslında tehlikeli? (düşük olmalı)
    guvenli_denen = k[:, GUVENLI].sum()
    yanlis = k[np.ix_(tehlikeli, GUVENLI)].sum() / guvenli_denen if guvenli_denen else float("nan")
    return float(np.nanmean(iou)), iou, float(yanlis)
