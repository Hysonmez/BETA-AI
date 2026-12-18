"""Görüntü analizi: kare temiz mi, sisli mi, sis ne kadar yoğun?

Girdi BGR uint8 görüntüdür. Ölçüm 160x120 boyutunda yapılır (birkaç milisaniye).
"""
import cv2
import numpy as np

ANALIZ_BOYUTU = (160, 120)   # (genişlik, yükseklik)
PENCERE = 5                  # karanlık kanal penceresi
YUZDELIK = 1                 # karanlık kanal haritasının alt dilimi
# Eşikler sentetik sisli eğitim karolarında seçildi, doğrulama karolarında denendi.
SIS_ESIGI = 0.176            # bu değerin üstü sisli sayılır
# Yoğunluk sınırları (yalnızca bilgi amaçlıdır, iyileştirme parametrelerini değiştirmez).
ORTA_ESIGI = 0.352
YOGUN_ESIGI = 0.516


def karanlik_kanal(goruntu):
    """Karanlık kanal haritasının alt %1'lik değeri (0-1). Sis arttıkça yükselir."""
    kucuk = cv2.resize(goruntu, ANALIZ_BOYUTU, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    harita = cv2.erode(kucuk.min(axis=2), np.ones((PENCERE, PENCERE), np.uint8))
    return float(np.percentile(harita, YUZDELIK))


def analiz_et(goruntu):
    """{"sisli": bool, "yogunluk": "yok" | "hafif" | "orta" | "yogun", "olcut": float}"""
    olcut = karanlik_kanal(goruntu)
    if olcut < SIS_ESIGI:
        yogunluk = "yok"
    elif olcut < ORTA_ESIGI:
        yogunluk = "hafif"
    elif olcut < YOGUN_ESIGI:
        yogunluk = "orta"
    else:
        yogunluk = "yogun"
    return {"sisli": yogunluk != "yok", "yogunluk": yogunluk, "olcut": olcut}
