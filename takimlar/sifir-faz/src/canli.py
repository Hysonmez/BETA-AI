"""Canlı hasar haritası (demo). Kartta yerel OpenCV penceresinde çalışır, internet gerekmez.

    python3 src/canli.py --vurucu /dev/ttyACM0 --cihaz plughw:1,0 --satirlar 0-2      # video: 2-3 satır
    python3 src/canli.py --vurucu el --gercek-harita test-seti/hasar_haritasi.csv      # el ile tıklatma
    python3 src/canli.py --klasor test-seti --gercek-harita test-seti/hasar_haritasi.csv   # sensörsüz prova

Tuşlar: boşluk = duraklat/devam, s = ekran görüntüsü, q / Esc = çıkış
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

K = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, K)
from cikarim import Model  # noqa: E402
from harita import harita_dogrulugu, hucre_karari  # noqa: E402
from onisleme import vurustan_ozellik  # noqa: E402
from veri import IZGARA, harita_oku  # noqa: E402
from vurucu import olustur  # noqa: E402

G, Y = 1280, 720
ARKA = (32, 26, 22)
METIN = (235, 235, 235)
SOLUK = (150, 150, 150)
RENK = [(80, 175, 76), (0, 152, 255), (54, 67, 244)]      # BGR: yeşil, turuncu, kırmızı
AD = ["SAGLAM", "DELAMINASYON", "DARBE HASARI"]           # OpenCV yazı tipi Türkçe karakter çizemez
HUCRE = 64


def yaz(img, s, xy, olcek=0.6, renk=METIN, kalin=1):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, olcek, renk, kalin, cv2.LINE_AA)


def izgara_ciz(img, x0, y0, karar, guven, baslik, aktif=None, boyut=HUCRE):
    yaz(img, baslik, (x0, y0 - 28), 0.65)
    for r in range(IZGARA):
        for c in range(IZGARA):
            p1 = (x0 + c * boyut, y0 + r * boyut)
            p2 = (p1[0] + boyut - 4, p1[1] + boyut - 4)
            k = karar[r, c]
            if k >= 0:
                a = 0.35 + 0.65 * float(guven[r, c])          # renk yoğunluğu = model güveni
                renk = tuple(int(a * v + (1 - a) * b) for v, b in zip(RENK[k], ARKA))
                cv2.rectangle(img, p1, p2, renk, -1)
            elif k == -2:                                       # belirsiz (gerçek haritada)
                cv2.rectangle(img, p1, p2, (90, 90, 90), -1)
            else:
                cv2.rectangle(img, p1, p2, (60, 54, 50), -1)
            if aktif == (r, c):
                cv2.rectangle(img, (p1[0] - 2, p1[1] - 2), (p2[0] + 2, p2[1] + 2), (255, 255, 255), 2)
    for i in range(IZGARA):
        yaz(img, str(i), (x0 - 18, y0 + i * boyut + boyut // 2 + 5), 0.45, SOLUK)
        yaz(img, str(i), (x0 + i * boyut + boyut // 2 - 6, y0 - 6), 0.45, SOLUK)


def ciz(durum, son_lm, son_p, gecikme, saglayici, aktif, mesaj, gercek=None, dogruluk=None):
    img = np.full((Y, G, 3), ARKA, np.uint8)
    yaz(img, "SIFIR FAZ  |  Yapay zeka destekli akustik tiklatma testi", (40, 40), 0.8, METIN, 2)
    karar, guven = durum
    izgara_ciz(img, 60, 120, karar, guven, "Model hasar haritasi", aktif)
    x0 = 660
    if gercek is not None:
        g = np.where(gercek >= 0, gercek, -2)
        izgara_ciz(img, x0 + 40, 120, g, np.ones_like(guven), "Gercek hasar haritasi")
        if dogruluk is not None:
            yaz(img, f"Hucre bazinda ortusme: %{100 * dogruluk:.1f}", (x0 + 40, 655), 0.8, (120, 230, 120), 2)
    else:
        yaz(img, "Son vurusun log-mel spektrogrami", (x0, 92), 0.65)
        if son_lm is not None:
            s = cv2.normalize(son_lm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)[::-1]
            s = cv2.applyColorMap(cv2.resize(s, (560, 256), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_VIRIDIS)
            img[120:376, x0:x0 + 560] = s
            yaz(img, "zaman (0,5 s) ->", (x0 + 420, 394), 0.45, SOLUK)
            yaz(img, "frekans ^", (x0, 394), 0.45, SOLUK)
        yaz(img, "Sinif olasiliklari", (x0, 435), 0.65)
        for i in range(3):
            y = 455 + i * 48
            p = float(son_p[i]) if son_p is not None else 0.0
            cv2.rectangle(img, (x0 + 190, y), (x0 + 470, y + 30), (60, 54, 50), -1)
            cv2.rectangle(img, (x0 + 190, y), (x0 + 190 + int(280 * p), y + 30), RENK[i], -1)
            yaz(img, AD[i], (x0, y + 22), 0.6)
            yaz(img, f"{100 * p:5.1f}%", (x0 + 485, y + 22), 0.6, METIN)
    taranan = int((karar >= 0).sum())
    alt = f"Isleme gecikmesi: {gecikme:5.1f} ms   |   Taranan hucre: {taranan}/{IZGARA * IZGARA}   |   Hizlandirici: {saglayici}   |   Cevrimdisi"
    cv2.rectangle(img, (0, Y - 50), (G, Y), (45, 38, 34), -1)
    yaz(img, alt, (40, Y - 18), 0.6)
    for i in range(3):
        cv2.rectangle(img, (60 + i * 190, 645), (78 + i * 190, 663), RENK[i], -1)
        yaz(img, AD[i], (86 + i * 190, 660), 0.5, SOLUK)
    if mesaj:
        yaz(img, mesaj, (330, 92), 0.55, (0, 200, 255))
    return img


def aralik(s):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(t) for t in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(K, "..", "model"))
    ap.add_argument("--klasor", help="Sensör yerine bu klasördeki WAV kayıtlarını oynat")
    ap.add_argument("--cihaz", default="default", help="USB ses kartının ALSA adı (arecord -l), örn. plughw:1,0")
    ap.add_argument("--vurucu", default="el", help="Seri port veya 'el'")
    ap.add_argument("--vurus", type=int, default=3, help="Hücre başına vuruş (çoğunluk oyu)")
    ap.add_argument("--satirlar", default="0-7")
    ap.add_argument("--gercek-harita", help="Tarama bitince yan yana gösterilecek hasar haritası CSV")
    ap.add_argument("--cikti", default=os.path.join(K, "..", "cikti"))
    ap.add_argument("--gorunmez", action="store_true", help="Pencere açma, yalnız sonuç görüntüsünü kaydet")
    ap.add_argument("--hiz", type=float, default=1.0, help="Klasör modunda oynatma hızı")
    ap.add_argument("--xy", action="store_true", help="XY tablası kafayı kendisi taşıyor; hücre başında bekleme")
    a = ap.parse_args()

    model = Model(a.model)
    if a.klasor:
        from ses import KlasorKaynagi
        kaynak = KlasorKaynagi(a.klasor, a.hiz)
    else:
        from ses import SensorGirisi
        kaynak = SensorGirisi(a.cihaz)
    vurucu = olustur(a.vurucu)
    karar = np.full((IZGARA, IZGARA), -1)
    guven = np.zeros((IZGARA, IZGARA))
    son_lm = son_p = None
    gecikmeler = []
    os.makedirs(a.cikti, exist_ok=True)
    pencere = "Sifir Faz"
    if not a.gorunmez:
        cv2.namedWindow(pencere, cv2.WINDOW_NORMAL)

    def goster(img, bekle=1):
        if a.gorunmez:
            return -1
        cv2.imshow(pencere, img)
        return cv2.waitKey(bekle) & 0xFF

    cikis = False
    for r in aralik(a.satirlar):
        for c in range(IZGARA):
            olas = []
            k = 0
            # Vurucu kafası elle taşınıyorsa: hücreye getirilene kadar bekle (XY tablası varsa --xy ile atlanır)
            if vurucu is not None and not a.klasor and not a.xy:
                msj = f"Kafayi hucre {r}{c}'ye getirin, Enter'a basin"
                if a.gorunmez:
                    input(msj + " ")
                else:
                    while True:
                        tus = goster(ciz((karar, guven), son_lm, son_p, np.mean(gecikmeler[-20:]) if gecikmeler else 0,
                                         model.saglayici, (r, c), msj), 50)
                        if tus in (13, 10):
                            break
                        if tus in (ord("q"), 27):
                            cikis = True
                            break
            while len(olas) < a.vurus and not cikis:
                msj = "Hucreye el ile vurun..." if vurucu is None and not a.klasor else ""
                tus = goster(ciz((karar, guven), son_lm, son_p, np.mean(gecikmeler[-20:]) if gecikmeler else 0,
                                 model.saglayici, (r, c), msj))
                if tus in (ord("q"), 27):
                    cikis = True
                    break
                if tus == ord(" "):
                    while goster(ciz((karar, guven), son_lm, son_p, 0, model.saglayici, (r, c), "DURAKLATILDI"),
                                 50) != ord(" "):
                        pass
                x = kaynak.vurus_al((r, c), k, vurucu)
                k += 1
                if x is None:
                    if a.klasor:
                        break
                    continue
                t0 = time.perf_counter()
                lm, _ = vurustan_ozellik(x)
                if lm is None:
                    continue
                p = model.olasilik(lm)
                olas.append(p)
                karar[r, c], guven[r, c] = hucre_karari(olas)
                gecikmeler.append((time.perf_counter() - t0) * 1000)
                son_lm, son_p = lm, p
            if cikis:
                break
        if cikis:
            break

    gercek = dogruluk = None
    if a.gercek_harita:
        gercek = harita_oku(a.gercek_harita)
        dogruluk = harita_dogrulugu(karar, gercek)
    son = ciz((karar, guven), son_lm, son_p, np.mean(gecikmeler) if gecikmeler else 0, model.saglayici,
              None, "", gercek, dogruluk)
    damga = time.strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(os.path.join(a.cikti, f"harita_{damga}.png"), son)
    with open(os.path.join(a.cikti, f"harita_{damga}.json"), "w", encoding="utf-8") as f:
        json.dump({"karar": karar.tolist(), "guven": np.round(guven, 3).tolist(),
                   "ortalama_gecikme_ms": round(float(np.mean(gecikmeler)), 2) if gecikmeler else None,
                   "hucre_dogrulugu": dogruluk, "hizlandirici": model.saglayici}, f, indent=1)
    print(f"kaydedildi: {os.path.join(a.cikti, f'harita_{damga}.png')}  ortüşme: {dogruluk}  "
          f"gecikme: {np.mean(gecikmeler) if gecikmeler else 0:.1f} ms")
    if not a.gorunmez:
        while goster(son, 100) not in (ord("q"), 27):
            if cv2.getWindowProperty(pencere, cv2.WND_PROP_VISIBLE) < 1:
                break
    kaynak.kapat()


if __name__ == "__main__":
    main()
