"""Canlı demo: D435i'den (ya da kayıtlı bir klasörden) tek RGB kameradan derinlik + odometri + engel haritası.

Kaynak: pyrealsense2 kuruluysa ve --kayit verilmediyse canlı kamera; yoksa --kayit ile verilen
src/kaydet.py biçimindeki klasör. Görüntü (renk | model derinliği | D435i derinliği | engel haritası + yörünge)
pencereye ya da --video ile MP4 dosyasına yazılır. Sonunda harita (--cikti) kaydedilir.

Değerlendirmede KULLANILMAZ.

  sudo python3 -m src.canli --video demo.mp4 --cikti cikti/canli          # kamera
  python3 -m src.canli --kayit kayitlar/seq01 --video demo.mp4             # kayıtlı klasör
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .ayarlar import ARTIFACT_DIZINI, MODEL_YOLU
from .derinlik import DerinlikTahmini, renklendir
from .fuzyon import BILINMEYEN, VokselHarita
from .geometri import tum_yaz
from .odometri import Odometri
from .veri import IcParametreler, Kare
from .veri.kayit import KayitSekansi

log = logging.getLogger("canli")
PANEL_Y, PANEL_G = 360, 480


class CanliKamera:
    """D435i'den renge hizalı RGB-D kareleri (Sekans arayüzü).

    Kurulum satırları librealsense align-depth2color.py örneğine (Apache 2.0) dayanır; bkz. src/kaydet.py.
    """

    def __init__(self, filtre: bool = False) -> None:
        import pyrealsense2 as rs

        self._rs = rs
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        profile = self.pipeline.start(config)
        self.olcek = profile.get_device().first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.ic = IcParametreler(i.fx, i.fy, i.ppx, i.ppy, i.width, i.height, self.olcek)
        self.filtreler = [rs.spatial_filter(), rs.temporal_filter(), rs.hole_filling_filter()] if filtre else []
        self.dur = threading.Event()

    def __len__(self) -> int:
        return 0  # bilinmiyor

    def kareler(self) -> Iterator[Kare]:
        try:
            while not self.dur.is_set():
                hizali = self.align.process(self.pipeline.wait_for_frames())
                d, r = hizali.get_depth_frame(), hizali.get_color_frame()
                if not d or not r:
                    continue
                for f in self.filtreler:
                    d = f.process(d)
                derinlik = np.asanyarray(d.get_data()).astype(np.float32) * np.float32(self.olcek)
                yield Kare(r.get_timestamp() / 1000.0, np.asanyarray(r.get_data()).copy(), derinlik)
        finally:
            self.pipeline.stop()

    def gercek_yorunge(self) -> None:
        return None


def harita_paneli(harita: VokselHarita, pozlar: list[np.ndarray]) -> np.ndarray:
    """Occupancy grid'i (yukarı = ileri z) yörünge ve güncel kamerayla birlikte çizer."""
    grid, meta = harita.occupancy_grid()
    panel = cv2.cvtColor(grid, cv2.COLOR_GRAY2BGR)
    cozunurluk, (x0, z0) = meta["cozunurluk_m"], meta["orijin_xz_m"]
    if pozlar:
        xz = np.array([[T[0, 3], T[2, 3]] for T in pozlar])
        ij = np.floor((xz - [x0, z0]) / cozunurluk).astype(np.int32)  # (sütun, satır)
        # Yörünge haritanın dışına taşıyorsa tuvali bilinmeyen hücrelerle genişlet
        alt = np.minimum(ij.min(0), 0)
        ust = np.maximum(ij.max(0) + 1, [panel.shape[1], panel.shape[0]])
        if (alt < 0).any() or (ust > [panel.shape[1], panel.shape[0]]).any():
            genis = np.full((ust[1] - alt[1], ust[0] - alt[0], 3), BILINMEYEN, np.uint8)
            genis[-alt[1]:-alt[1] + panel.shape[0], -alt[0]:-alt[0] + panel.shape[1]] = panel
            panel, ij = genis, ij - alt
        if len(ij) >= 2:
            cv2.polylines(panel, [ij.reshape(-1, 1, 2)], False, (0, 160, 255), 1)
        cv2.circle(panel, tuple(int(v) for v in ij[-1]), 2, (0, 0, 255), -1)
    panel = cv2.flip(panel, 0)  # ileri (z+) yukarıda görünsün
    oran = min(PANEL_G / panel.shape[1], PANEL_Y / panel.shape[0])
    panel = cv2.resize(panel, (max(1, int(panel.shape[1] * oran)), max(1, int(panel.shape[0] * oran))),
                       interpolation=cv2.INTER_NEAREST)
    tuval = np.full((PANEL_Y, PANEL_G, 3), BILINMEYEN, np.uint8)
    tuval[: panel.shape[0], : panel.shape[1]] = panel
    return tuval


def kompozit(kare: Kare, tahmin: np.ndarray, harita_gorsel: np.ndarray, bilgi: str) -> np.ndarray:
    paneller = [cv2.resize(p, (PANEL_G, PANEL_Y)) for p in (kare.renk, renklendir(tahmin), renklendir(kare.derinlik))]
    goruntu = np.vstack([np.hstack(paneller[:2]), np.hstack([paneller[2], harita_gorsel])])
    for yazi, x, y in (("Model derinligi", PANEL_G, PANEL_Y), ("D435i (referans)", 0, 2 * PANEL_Y),
                       ("Engel haritasi", PANEL_G, 2 * PANEL_Y)):
        cv2.putText(goruntu, yazi, (x + 8, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(goruntu, bilgi, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return goruntu


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    a = argparse.ArgumentParser(description="Tek kameradan derinlik ve haritalama demosu")
    a.add_argument("--kayit", type=Path, help="kayıtlı sekans klasörü (verilmezse canlı kamera)")
    a.add_argument("--model", type=Path, default=MODEL_YOLU)
    a.add_argument("--tidl-artifact", type=Path, default=ARTIFACT_DIZINI)
    a.add_argument("--kamera-derinligi", action="store_true",
                   help="odometri ve haritada model tahmini yerine D435i derinliğini kullan (karşılaştırma için)")
    a.add_argument("--video", type=Path, help="görüntüyü bu MP4 dosyasına yaz (pencere açma)")
    a.add_argument("--cikti", type=Path, help="bittiğinde harita ve yörüngenin yazılacağı klasör")
    a.add_argument("--sure", type=float, default=0, help="saniye; 0 = sınırsız (Ctrl+C)")
    a.add_argument("--harita-her", type=int, default=10, help="harita paneli her kaç karede bir yenilensin")
    a.add_argument("--filtre", action="store_true", help="canlı kamerada derinlik filtrelerini aç")
    ayar = a.parse_args(argv)

    if ayar.kayit is not None:
        kaynak = KayitSekansi(ayar.kayit)
        log.info("Kaynak: kayıtlı klasör %s (%d kare)", ayar.kayit, len(kaynak))
    else:
        try:
            kaynak = CanliKamera(ayar.filtre)
        except ImportError:
            log.error("pyrealsense2 kurulu değil; --kayit ile kayıtlı bir klasör verin "
                      "(kurulum: pip install -r requirements-demo.txt)")
            return 2
        log.info("Kaynak: canlı D435i")

    dur = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: dur.set())
    if isinstance(kaynak, CanliKamera):
        kaynak.dur = dur

    model = DerinlikTahmini(ayar.model, ayar.tidl_artifact)
    odo = Odometri(kaynak.ic)
    harita = VokselHarita()
    pozlar, zamanlar = [], []
    yazici, pencere = None, ayar.video is None
    harita_gorsel = np.full((PANEL_Y, PANEL_G, 3), BILINMEYEN, np.uint8)
    baslangic = time.monotonic()
    son = time.perf_counter()

    for no, kare in enumerate(kaynak.kareler()):
        if dur.is_set() or (ayar.sure > 0 and time.monotonic() - baslangic > ayar.sure):
            break
        tahmin = model.tahmin(kare.renk)
        derinlik = kare.derinlik if ayar.kamera_derinligi else tahmin
        sonuc = odo.isle(kare.renk, derinlik)
        if sonuc.basarili:
            harita.isle(derinlik, kaynak.ic, sonuc.poz)
        pozlar.append(sonuc.poz)
        zamanlar.append(kare.zaman)
        if no % max(1, ayar.harita_her) == 0:
            harita_gorsel = harita_paneli(harita, pozlar)
        simdi = time.perf_counter()
        bilgi = (f"{1.0 / max(simdi - son, 1e-6):4.1f} FPS | {model.saglayici.replace('ExecutionProvider', '')} | "
                 f"inlier {sonuc.inlier} | {len(harita)} voksel")
        son = simdi
        goruntu = kompozit(kare, tahmin, harita_gorsel, bilgi)

        if ayar.video is not None:
            if yazici is None:
                ayar.video.parent.mkdir(parents=True, exist_ok=True)
                yazici = cv2.VideoWriter(str(ayar.video), cv2.VideoWriter_fourcc(*"mp4v"), 15.0,
                                         (goruntu.shape[1], goruntu.shape[0]))
            yazici.write(goruntu)
        elif pencere:
            try:
                cv2.imshow("gallipoli-gemstone", goruntu)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            except cv2.error:
                log.warning("Pencere açılamadı (opencv-python-headless GUI içermez). --video ile dosyaya yazın.")
                pencere = False

    if yazici is not None:
        yazici.release()
        log.info("Video yazıldı: %s", ayar.video)
    if ayar.cikti is not None and pozlar:
        harita.kaydet(ayar.cikti, "canli")
        tum_yaz(ayar.cikti / "canli_yorunge.txt", np.array(zamanlar), np.array(pozlar))
        log.info("Harita kaydedildi: %s", ayar.cikti)
    log.info("%d kare işlendi; odometri kayıp kare: %d", len(pozlar), odo.kayip_sayisi)
    return 0


if __name__ == "__main__":
    sys.exit(main())
