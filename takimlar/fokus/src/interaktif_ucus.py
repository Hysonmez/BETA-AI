#!/usr/bin/env python3
"""İnteraktif İHA Uçuş Rotası Çizme ve Gerçek Zamanlı Görsel Konumlandırma Test Aracı.

Kullanım:
    python src/interaktif_ucus.py

Kontroller:
    Sol Tık + Sürükle : Harita üzerinde kendi uçuş rotanı çiz
    SPACE / ENTER     : Çizdiğin rotada İHA uçuşunu başlat
    C                 : Rotayı temizle ve yeni rota çiz
    R                 : Kamera dönüş modunu değiştir (Rota Yönü <-> Rastgele 0-360°)
    B                 : Kamera bozulmasını (ışık/perspektif/bulanıklık) aç/kapat
    S                 : Son uçuşun özet görselini kaydet
    Q / ESC           : Çıkış
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

KOK = Path(__file__).resolve().parent.parent
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from src.cikarim import GoruntuKodlayici
from src.eslestirme import HaritaIndeksi
from src.zamansal_filtre import ZamansalKonumFiltresi


def rotayi_esit_ornekleyerek_yumusat(noktalar: list[tuple[float, float]], adim_px: float = 28.0) -> list[tuple[float, float]]:
    """Kullanıcının çizdiği ham fare noktalarını sabit hızlı pürüzsüz İHA duraklarına dönüştürür."""
    if len(noktalar) < 2:
        return noktalar

    # Önce çok yakın tekrar noktaları temizle
    temiz = [noktalar[0]]
    for x, y in noktalar[1:]:
        if math.hypot(x - temiz[-1][0], y - temiz[-1][1]) >= 4.0:
            temiz.append((x, y))
    if len(temiz) < 2:
        return temiz

    # Kümülatif yay uzunluğu boyunca eşit aralıklı örnekleme
    yay = [0.0]
    for i in range(1, len(temiz)):
        yay.append(yay[-1] + math.hypot(temiz[i][0] - temiz[i - 1][0], temiz[i][1] - temiz[i - 1][1]))
    toplam = yay[-1]
    if toplam < adim_px:
        return temiz

    hedef_mesafeler = np.arange(0.0, toplam + 1e-6, adim_px)
    xs = np.array([p[0] for p in temiz], dtype=np.float64)
    ys = np.array([p[1] for p in temiz], dtype=np.float64)
    y_arr = np.array(yay, dtype=np.float64)

    ornek_x = np.interp(hedef_mesafeler, y_arr, xs)
    ornek_y = np.interp(hedef_mesafeler, y_arr, ys)
    return [(float(x), float(y)) for x, y in zip(ornek_x, ornek_y)]


def ucus_karesi_uret(
    harita: np.ndarray,
    merkez_x: float,
    merkez_y: float,
    aci_derece: float,
    olcek: float,
    rng: np.random.Generator,
    hedef_boyut: int = 224,
    bozulma_aktif: bool = True,
) -> np.ndarray:
    """Geniş tamponla siyah köşesiz döndürülmüş ve isteğe bağlı gerçekçi bozulmalı İHA karesi üretir."""
    h, w = harita.shape[:2]
    kirp = int(round(hedef_boyut / olcek))
    tampon = int(math.ceil(kirp * 1.75))
    if tampon % 2 == 1:
        tampon += 1
    yari = tampon // 2

    x1, y1 = int(round(merkez_x)) - yari, int(round(merkez_y)) - yari
    x2, y2 = x1 + tampon, y1 + tampon

    yama = harita[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        yama = cv2.copyMakeBorder(
            yama, max(0, -y1), max(0, y2 - h), max(0, -x1), max(0, x2 - w), cv2.BORDER_REFLECT_101
        )

    M = cv2.getRotationMatrix2D((tampon * 0.5, tampon * 0.5), aci_derece, 1.0)
    donmus = cv2.warpAffine(yama, M, (tampon, tampon), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    cx, cy, r = tampon * 0.5, tampon * 0.5, kirp * 0.5
    src_pts = np.array([[cx - r, cy - r], [cx + r, cy - r], [cx + r, cy + r], [cx - r, cy + r]], dtype=np.float32)
    if bozulma_aktif:
        src_pts = src_pts + rng.uniform(-0.055, 0.055, size=(4, 2)).astype(np.float32) * kirp
    dst_pts = np.array([[0, 0], [hedef_boyut - 1, 0], [hedef_boyut - 1, hedef_boyut - 1], [0, hedef_boyut - 1]], dtype=np.float32)
    P = cv2.getPerspectiveTransform(src_pts, dst_pts)
    gor = cv2.warpPerspective(donmus, P, (hedef_boyut, hedef_boyut), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    if bozulma_aktif:
        gor = np.clip(gor.astype(np.float32) * float(rng.uniform(0.86, 1.14)) + float(rng.uniform(-14.0, 14.0)), 0, 255).astype(np.uint8)
        if rng.random() < 0.35:
            gor = cv2.GaussianBlur(gor, (3, 3), float(rng.uniform(0.4, 0.9)))
    return gor


class InteraktifUcusUygulamasi:
    def __init__(
        self,
        harita_yolu: Path,
        model_yolu: Path,
        indeks_yolu: Path,
        artefakt_dizini: Path | None = None,
        panel_boyutu: int = 720,
    ) -> None:
        self.harita = cv2.imread(str(harita_yolu), cv2.IMREAD_COLOR)
        if self.harita is None:
            raise FileNotFoundError(f"Harita okunamadı: {harita_yolu}")
        self.harita_h, self.harita_w = self.harita.shape[:2]

        self.kodlayici = GoruntuKodlayici(onnx_yolu=model_yolu, artefakt_dizini=artefakt_dizini)
        self.kodlayici.isin(3)

        # Eğer verilen harita ile mevcut indeks boyutu uyuşmuyorsa anında yeni indeks hesapla
        if indeks_yolu.is_file():
            ind = HaritaIndeksi.yukle(indeks_yolu)
            if ind.harita_genislik == self.harita_w and ind.harita_yukseklik == self.harita_h and ind.harita_adi == harita_yolu.stem:
                self.indeks = ind
            else:
                self.indeks = self._hizli_indeksle(harita_yolu.stem)
        else:
            self.indeks = self._hizli_indeksle(harita_yolu.stem)

        self.panel_h = panel_boyutu
        self.panel_w = int(round(self.harita_w * (panel_boyutu / self.harita_h)))
        self.sol_w = 370
        self.olcek_x = self.panel_w / self.harita_w
        self.olcek_y = self.panel_h / self.harita_h
        self.harita_onizleme = cv2.resize(self.harita, (self.panel_w, self.panel_h), interpolation=cv2.INTER_AREA)

        # Durum değişkenleri
        self.ciziliyor = False
        self.ham_rota: list[tuple[float, float]] = []
        self.ucus_duraklari: list[tuple[float, float]] = []
        self.filtre_izi: list[tuple[float, float]] = []
        self.ham_izi: list[tuple[float, float]] = []
        self.gercek_gecilen: list[tuple[float, float]] = []
        self.ham_hatalar: list[float] = []
        self.filtre_hatalar: list[float] = []
        self.sureler_ms: list[float] = []

        self.son_kare = np.full((224, 224, 3), 36, dtype=np.uint8)
        self.son_bilgi = {
            "durum": "HARITADA ROTA CIZ (Sol Tik + Surukle)",
            "fps": 0.0,
            "ms": 0.0,
            "benzerlik": 0.0,
            "aci": 0.0,
            "ham_hata": 0.0,
            "filtre_hata": 0.0,
        }
        self.rastgele_donus = False   # False: Rota yönüne göre dön | True: 0-360° rastgele dön
        self.bozulma_aktif = True
        self.ucuyor = False
        self.ucus_indisi = 0
        self.filtre: ZamansalKonumFiltresi | None = None
        self.rng = np.random.default_rng(2026)
        self.son_panel: np.ndarray | None = None

    def _hizli_indeksle(self, harita_adi: str) -> HaritaIndeksi:
        print(f"Yeni harita için anlık indeks oluşturuluyor ({harita_adi})...", flush=True)
        karo, adim = 224, 112
        ys = list(range(0, self.harita_h - karo + 1, adim))
        xs = list(range(0, self.harita_w - karo + 1, adim))
        if ys[-1] != self.harita_h - karo:
            ys.append(self.harita_h - karo)
        if xs[-1] != self.harita_w - karo:
            xs.append(self.harita_w - karo)
        vektorler, koordlar = [], []
        for y0 in ys:
            for x0 in xs:
                v, _ = self.kodlayici.kodla(self.harita[y0 : y0 + karo, x0 : x0 + karo])
                vektorler.append(v)
                koordlar.append((x0 + karo * 0.5, y0 + karo * 0.5))
        return HaritaIndeksi(np.stack(vektorler), np.array(koordlar, dtype=np.float32), karo, adim, self.harita_w, self.harita_h, harita_adi)

    def _temizle(self) -> None:
        self.ciziliyor = False
        self.ucuyor = False
        self.ucus_indisi = 0
        self.ham_rota.clear()
        self.ucus_duraklari.clear()
        self.filtre_izi.clear()
        self.ham_izi.clear()
        self.gercek_gecilen.clear()
        self.ham_hatalar.clear()
        self.filtre_hatalar.clear()
        self.sureler_ms.clear()
        self.son_kare = np.full((224, 224, 3), 36, dtype=np.uint8)
        self.son_bilgi["durum"] = "HARITADA ROTA CIZ (Sol Tik + Surukle)"

    def _ucusu_baslat(self) -> None:
        if len(self.ham_rota) < 2:
            self.son_bilgi["durum"] = "ONCE HARITADA ROTA CIZ!"
            return
        self.ucus_duraklari = rotayi_esit_ornekleyerek_yumusat(self.ham_rota, adim_px=28.0)
        self.filtre = ZamansalKonumFiltresi(indeks=self.indeks, sigma_px=max(180.0, self.indeks.adim * 2.0))
        self.filtre_izi.clear()
        self.ham_izi.clear()
        self.gercek_gecilen.clear()
        self.ham_hatalar.clear()
        self.filtre_hatalar.clear()
        self.sureler_ms.clear()
        self.ucus_indisi = 0
        self.ucuyor = True
        self.son_bilgi["durum"] = f"UCUS AKTIF ({len(self.ucus_duraklari)} kare)"

    def _ucus_adimi(self) -> None:
        if not self.ucuyor or self.filtre is None:
            return
        if self.ucus_indisi >= len(self.ucus_duraklari):
            self.ucuyor = False
            self.son_bilgi["durum"] = "UCUS TAMAMLANDI! [C]: Yeni Rota"
            return

        gx, gy = self.ucus_duraklari[self.ucus_indisi]
        # Uçuş yönü açısı veya serbest 0-360° dönüş
        if self.rastgele_donus:
            aci = float(self.rng.uniform(0.0, 360.0))
        else:
            if self.ucus_indisi + 1 < len(self.ucus_duraklari):
                nx, ny = self.ucus_duraklari[self.ucus_indisi + 1]
                aci = math.degrees(math.atan2(ny - gy, nx - gx)) % 360.0
            elif self.ucus_indisi > 0:
                px, py = self.ucus_duraklari[self.ucus_indisi - 1]
                aci = math.degrees(math.atan2(gy - py, gx - px)) % 360.0
            else:
                aci = 0.0

        olcek = float(self.rng.uniform(0.90, 1.12)) if self.bozulma_aktif else 1.0
        kare = ucus_karesi_uret(
            self.harita, gx, gy, aci, olcek, self.rng, hedef_boyut=self.indeks.karo_boyutu, bozulma_aktif=self.bozulma_aktif
        )
        self.son_kare = kare

        vektor, kod_ms = self.kodlayici.kodla(kare)
        t_f = time.perf_counter()
        sonuc = self.filtre.guncelle(vektor)
        toplam_ms = kod_ms + (time.perf_counter() - t_f) * 1000.0

        ham_hata = math.hypot(sonuc.ham_x - gx, sonuc.ham_y - gy)
        filtre_hata = math.hypot(sonuc.x - gx, sonuc.y - gy)

        self.gercek_gecilen.append((gx, gy))
        self.ham_izi.append((sonuc.ham_x, sonuc.ham_y))
        self.filtre_izi.append((sonuc.x, sonuc.y))
        self.ham_hatalar.append(ham_hata)
        self.filtre_hatalar.append(filtre_hata)
        self.sureler_ms.append(toplam_ms)

        self.son_bilgi.update(
            {
                "durum": f"UCUS: {self.ucus_indisi + 1}/{len(self.ucus_duraklari)} kare",
                "fps": 1000.0 / max(toplam_ms, 0.1),
                "ms": toplam_ms,
                "benzerlik": sonuc.benzerlik,
                "aci": aci,
                "ham_hata": ham_hata,
                "filtre_hata": filtre_hata,
            }
        )
        self.ucus_indisi += 1

    def _fare_olayi(self, olay: int, x: int, y: int, flags: int, param) -> None:
        # Yalnızca sağdaki harita alanındaki tıklamaları al
        mx = x - self.sol_w
        if mx < 0 or mx >= self.panel_w or y < 0 or y >= self.panel_h:
            if olay == cv2.EVENT_LBUTTONUP:
                self.ciziliyor = False
            return

        # Kenardan güvenli tampon içine sıkıştır
        tampon = 120.0
        hx = float(np.clip(mx / self.olcek_x, tampon, self.harita_w - tampon))
        hy = float(np.clip(y / self.olcek_y, tampon, self.harita_h - tampon))

        if olay == cv2.EVENT_LBUTTONDOWN:
            if self.ucuyor:
                return
            # Eğer önceki uçuş bitmişse yeni çizime temiz başla
            if self.gercek_gecilen:
                self._temizle()
            self.ciziliyor = True
            self.ham_rota.append((hx, hy))
            self.son_bilgi["durum"] = "ROTA CIZILIYOR... [SPACE]: Baslat"
        elif olay == cv2.EVENT_MOUSEMOVE and self.ciziliyor:
            self.ham_rota.append((hx, hy))
        elif olay == cv2.EVENT_LBUTTONUP and self.ciziliyor:
            self.ciziliyor = False
            self.ham_rota.append((hx, hy))
            self.son_bilgi["durum"] = f"ROTA HAZIR ({len(self.ham_rota)} nokta) | [SPACE]: Baslat"

    def _ciz(self) -> np.ndarray:
        sag = self.harita_onizleme.copy()

        # 1) Planlanan tam rota (soluk yeşil)
        plan = self.ucus_duraklari if self.ucus_duraklari else self.ham_rota
        if len(plan) >= 2:
            pts = np.array([[int(x * self.olcek_x), int(y * self.olcek_y)] for x, y in plan], dtype=np.int32)
            cv2.polylines(sag, [pts], False, (90, 175, 110), 2, cv2.LINE_AA)
            cv2.circle(sag, tuple(pts[0]), 6, (60, 240, 80), -1, cv2.LINE_AA)
            cv2.circle(sag, tuple(pts[-1]), 6, (40, 190, 255), 2, cv2.LINE_AA)

        # 2) Gerçek geçilen İHA yolu (parlak yeşil)
        if len(self.gercek_gecilen) >= 2:
            pts = np.array([[int(x * self.olcek_x), int(y * self.olcek_y)] for x, y in self.gercek_gecilen], dtype=np.int32)
            cv2.polylines(sag, [pts], False, (40, 240, 70), 3, cv2.LINE_AA)
        if self.gercek_gecilen:
            gx, gy = int(self.gercek_gecilen[-1][0] * self.olcek_x), int(self.gercek_gecilen[-1][1] * self.olcek_y)
            cv2.circle(sag, (gx, gy), 8, (40, 240, 70), 2, cv2.LINE_AA)

        # 3) Ham tek-kare tahmin noktaları (kırmızı çarpı)
        for hx, hy in self.ham_izi[-15:]:
            cv2.drawMarker(
                sag, (int(hx * self.olcek_x), int(hy * self.olcek_y)), (55, 65, 255), cv2.MARKER_TILTED_CROSS, 10, 1, cv2.LINE_AA
            )
        if self.ham_izi:
            hx, hy = int(self.ham_izi[-1][0] * self.olcek_x), int(self.ham_izi[-1][1] * self.olcek_y)
            cv2.drawMarker(sag, (hx, hy), (40, 60, 255), cv2.MARKER_TILTED_CROSS, 15, 2, cv2.LINE_AA)

        # 4) Bayesci filtreli tahmin izi (camgöbeği)
        if len(self.filtre_izi) >= 2:
            pts = np.array([[int(x * self.olcek_x), int(y * self.olcek_y)] for x, y in self.filtre_izi], dtype=np.int32)
            cv2.polylines(sag, [pts], False, (255, 220, 40), 3, cv2.LINE_AA)
        if self.filtre_izi:
            fx, fy = int(self.filtre_izi[-1][0] * self.olcek_x), int(self.filtre_izi[-1][1] * self.olcek_y)
            cv2.circle(sag, (fx, fy), 8, (255, 235, 60), -1, cv2.LINE_AA)
            cv2.circle(sag, (fx, fy), 12, (20, 20, 20), 2, cv2.LINE_AA)

        # Üst yardım şeridi
        cv2.rectangle(sag, (0, 0), (self.panel_w, 34), (18, 22, 28), -1)
        cv2.putText(
            sag,
            "Sol Tik+Surukle: Ciz | SPACE: Ucur | C: Temizle | R: Donus Modu | B: Bozulma | S: Kaydet | Q: Cikis",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (225, 235, 245),
            1,
            cv2.LINE_AA,
        )

        # Sol telemetri paneli
        sol = np.full((self.panel_h, self.sol_w, 3), 24, dtype=np.uint8)
        cam_view = cv2.resize(self.son_kare, (330, 330), interpolation=cv2.INTER_LINEAR)
        sol[18:348, 20:350] = cam_view
        cv2.rectangle(sol, (20, 18), (350, 348), (90, 210, 255), 2)
        cv2.putText(sol, "IHA ASAGI BAKAN KAMERA (224x224)", (36, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        donus_str = "Rastgele 0-360°" if self.rastgele_donus else "Rota Yonune Hizali"
        bozulma_str = "ACIK (Isik+Perspektif)" if self.bozulma_aktif else "KAPALI (Temiz)"

        satirlar = [
            ("GPS-DENIED EDGE GEOLOC", (80, 230, 255), 0.60, 2),
            (self.son_bilgi["durum"], (110, 245, 140), 0.48, 1),
            (f"Donus [R]: {donus_str}", (220, 225, 235), 0.46, 1),
            (f"Kamera Bozulma [B]: {bozulma_str}", (220, 225, 235), 0.46, 1),
            (f"Saglayici: {self.kodlayici.aktif_saglayici}", (200, 210, 220), 0.45, 1),
            (f"Hiz: {self.son_bilgi['fps']:.1f} FPS  ({self.son_bilgi['ms']:.1f} ms)", (240, 240, 240), 0.48, 1),
            (f"Anlik Aci: {self.son_bilgi['aci']:.0f} deg | Benz: {self.son_bilgi['benzerlik']:.3f}", (240, 240, 240), 0.46, 1),
            (f"Anlik Hata -> Ham: {self.son_bilgi['ham_hata']:.1f} px | Filtre: {self.son_bilgi['filtre_hata']:.1f} px", (255, 220, 90), 0.45, 1),
        ]

        if self.filtre_hatalar:
            ham_r1 = 100.0 * float(np.mean(np.array(self.ham_hatalar) <= 112.0))
            fil_r1 = 100.0 * float(np.mean(np.array(self.filtre_hatalar) <= 112.0))
            ham_med = float(np.median(self.ham_hatalar))
            fil_med = float(np.median(self.filtre_hatalar))
            satirlar.extend(
                [
                    ("--- UCUS OZETI ---", (90, 210, 255), 0.48, 1),
                    (f"Recall@1 (112px): Ham %{ham_r1:.1f} -> Filtre %{fil_r1:.1f}", (100, 255, 140), 0.46, 1),
                    (f"Medyan Hata: Ham {ham_med:.1f} px -> Filtre {fil_med:.1f} px", (100, 235, 255), 0.46, 1),
                ]
            )

        satirlar.extend(
            [
                ("Yesil: Cizdigin Gercek Rota", (60, 235, 90), 0.44, 1),
                ("Kirmizi X: Ham Tek-Kare Tahmini", (90, 100, 255), 0.44, 1),
                ("Camgobegi: Bayesci Filtreli Konum", (255, 225, 60), 0.44, 1),
            ]
        )

        y_txt = 378
        for metin, renk, olcek_f, kalinlik in satirlar:
            cv2.putText(sol, metin, (18, y_txt), cv2.FONT_HERSHEY_SIMPLEX, olcek_f, renk, kalinlik, cv2.LINE_AA)
            y_txt += 24

        panel = np.hstack([sol, sag])
        self.son_panel = panel
        return panel

    def calistir(self) -> None:
        pencere = "GPS-Denied Edge Geoloc - Kendi Ucus Rotani Ciz"
        cv2.namedWindow(pencere, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(pencere, self._fare_olayi)

        try:
            while True:
                if self.ucuyor:
                    self._ucus_adimi()
                panel = self._ciz()
                cv2.imshow(pencere, panel)

                # Pencere X tuşuyla kapatıldıysa çık
                if cv2.getWindowProperty(pencere, cv2.WND_PROP_VISIBLE) < 1:
                    break

                bekle = 35 if self.ucuyor else 16
                tus = cv2.waitKey(bekle) & 0xFF
                if tus in (ord("q"), ord("Q"), 27):
                    break
                elif tus in (32, 13):  # SPACE veya ENTER
                    self._ucusu_baslat()
                elif tus in (ord("c"), ord("C")):
                    self._temizle()
                elif tus in (ord("r"), ord("R")):
                    self.rastgele_donus = not self.rastgele_donus
                elif tus in (ord("b"), ord("B")):
                    self.bozulma_aktif = not self.bozulma_aktif
                elif tus in (ord("s"), ord("S")) and self.son_panel is not None:
                    kayit = KOK.parent.parent.parent / "ilk_prototip_cikti" / f"ozel_ucus_{int(time.time())}.png"
                    kayit.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(kayit), self.son_panel)
                    self.son_bilgi["durum"] = f"KAYDEDILDI: {kayit.name}"
        finally:
            cv2.destroyAllWindows()


def main() -> int:
    ayristirici = argparse.ArgumentParser(description="Haritada kendi uçuş rotanı çizip modeli canlı test et.")
    ayristirici.add_argument("--harita", type=Path, default=Path("docs/uydu_haritasi.jpg"))
    ayristirici.add_argument("--model", type=Path, default=Path("model/student_geoloc.onnx"))
    ayristirici.add_argument("--indeks", type=Path, default=Path("model/harita_indeksi.npz"))
    ayristirici.add_argument("--artefakt", type=Path, default=Path("model/tidl_artifacts"))
    ayristirici.add_argument("--boyut", type=int, default=720)
    ayarlar = ayristirici.parse_args()

    uygulama = InteraktifUcusUygulamasi(
        harita_yolu=ayarlar.harita,
        model_yolu=ayarlar.model,
        indeks_yolu=ayarlar.indeks,
        artefakt_dizini=ayarlar.artefakt,
        panel_boyutu=ayarlar.boyut,
    )
    uygulama.calistir()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
