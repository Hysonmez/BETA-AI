"""Intel RealSense D435i ile ekransız RGB-D + IMU kaydı.

Temel alınan: librealsense `wrappers/python/examples/align-depth2color.py`
(Apache 2.0, Copyright(c) 2017 RealSense, Inc.; https://github.com/realsenseai/librealsense).
Örnekten alınan kısımlar aşağıda "[örnekten]" diye işaretlidir: pipeline/config kurulumu, RGB
kamera denetimi, akışların açılması, depth_scale okunması, rs.align ile derinliği renge hizalama
ve hizalanmış karelerin numpy'ye alınması. Ekran gösterimi ve arka plan silme kaldırıldı; IMU,
filtreler, diske yazma, süre/kare seyreltme ve temiz kapanma bu projede eklendi.

Kayıt yapısı (src/veri/kayit.py okur):
  <cikti>/<seqNN>/renk/seqNN_000123.png       BGR8
  <cikti>/<seqNN>/derinlik/seqNN_000123.png   16 bit, mm (renge hizalı)
  <cikti>/<seqNN>/zaman.csv                   kare,zaman,renk,derinlik
  <cikti>/<seqNN>/imu.csv                     zaman,tur,x,y,z
  <cikti>/<seqNN>/kalibrasyon.json            fx, fy, cx, cy, genislik, yukseklik, depth_scale

Kullanım (kartta, kamera USB 3'e takılıyken):
  python3 -m src.kaydet --cikti kayitlar --sure 60 --her 3 --filtre

Değerlendirmede KULLANILMAZ; degerlendir.sh pyrealsense2'ye bağımlı değildir.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import queue
import re
import signal
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("kaydet")
GENISLIK, YUKSEKLIK, FPS = 640, 480, 30


def sonraki_sekans(cikti: Path) -> str:
    """cikti altındaki seqNN klasörlerine bakıp sıradaki adı döndürür (seq01, seq02, ...)."""
    numaralar = [int(m.group(1)) for d in cikti.glob("seq*") if (m := re.fullmatch(r"seq(\d+)", d.name))]
    return f"seq{max(numaralar, default=0) + 1:02d}"


class DiskYazici(threading.Thread):
    """PNG yazımını ana döngüden ayırır; kuyruk dolarsa kare atlanır (kamera beklemez)."""

    def __init__(self, dizin: Path, ad: str) -> None:
        super().__init__(daemon=True)
        self.dizin, self.ad = dizin, ad
        self.kuyruk: queue.Queue = queue.Queue(maxsize=90)
        self.atlanan = 0
        self.yazilan = 0
        (dizin / "renk").mkdir(parents=True, exist_ok=True)
        (dizin / "derinlik").mkdir(parents=True, exist_ok=True)
        self._csv_dosya = open(dizin / "zaman.csv", "w", newline="", encoding="utf-8")
        self._csv = csv.writer(self._csv_dosya)
        self._csv.writerow(["kare", "zaman", "renk", "derinlik"])

    def ekle(self, kare_no: int, zaman: float, renk: np.ndarray, derinlik: np.ndarray) -> None:
        try:
            self.kuyruk.put_nowait((kare_no, zaman, renk, derinlik))
        except queue.Full:
            self.atlanan += 1

    def run(self) -> None:
        while True:
            is_ = self.kuyruk.get()
            if is_ is None:
                break
            kare_no, zaman, renk, derinlik = is_
            dosya = f"{self.ad}_{kare_no:06d}.png"
            cv2.imwrite(str(self.dizin / "renk" / dosya), renk, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            cv2.imwrite(str(self.dizin / "derinlik" / dosya), derinlik, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            self._csv.writerow([kare_no, f"{zaman:.6f}", f"renk/{dosya}", f"derinlik/{dosya}"])
            self.yazilan += 1
        self._csv_dosya.close()

    def bitir(self) -> None:
        self.kuyruk.put(None)
        self.join()


class ImuKaydedici:
    """Gyro ve accel örneklerini ayrı bir pipeline'ın callback'inden imu.csv'ye yazar."""

    def __init__(self, yol: Path) -> None:
        self._dosya = open(yol, "w", newline="", encoding="utf-8")
        self._csv = csv.writer(self._dosya)
        self._csv.writerow(["zaman", "tur", "x", "y", "z"])
        self._kilit = threading.Lock()
        self.sayi = 0

    def geri_cagir(self, kare) -> None:  # pyrealsense2 motion_frame
        hareket = kare.as_motion_frame()
        veri = hareket.get_motion_data()
        tur = "gyro" if hareket.get_profile().stream_type().name == "gyro" else "accel"
        with self._kilit:
            self._csv.writerow([f"{hareket.get_timestamp() / 1000.0:.6f}", tur,
                                f"{veri.x:.6f}", f"{veri.y:.6f}", f"{veri.z:.6f}"])
            self.sayi += 1

    def kapat(self) -> None:
        with self._kilit:
            self._dosya.close()


def kaydet(cikti: Path, sure: float, her: int, filtre: bool, imu: bool, isinma: int) -> Path:
    import pyrealsense2 as rs  # yalnızca kayıtta gerekli

    dur = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: dur.set())
    signal.signal(signal.SIGTERM, lambda *_: dur.set())

    # [örnekten] pipeline ve config; RGB kamera denetimi
    pipeline = rs.pipeline()
    config = rs.config()
    pipeline_wrapper = rs.pipeline_wrapper(pipeline)
    pipeline_profile = config.resolve(pipeline_wrapper)
    device = pipeline_profile.get_device()
    if not any(s.get_info(rs.camera_info.name) == "RGB Camera" for s in device.sensors):
        raise SystemExit("Renk sensörü olan bir RealSense derinlik kamerası gerekli")

    # [örnekten] akışlar: derinlik Z16 ve renk BGR8, 640x480 @ 30
    config.enable_stream(rs.stream.depth, GENISLIK, YUKSEKLIK, rs.format.z16, FPS)
    config.enable_stream(rs.stream.color, GENISLIK, YUKSEKLIK, rs.format.bgr8, FPS)
    profile = pipeline.start(config)

    # [örnekten] depth_scale ve renge hizalama nesnesi
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale = depth_sensor.get_depth_scale()
    align = rs.align(rs.stream.color)

    # Hizalamadan sonra derinlik, renk kamerasının iç parametrelerini kullanır.
    ic = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    ad = sonraki_sekans(cikti)
    dizin = cikti / ad
    dizin.mkdir(parents=True)
    (dizin / "kalibrasyon.json").write_text(json.dumps({
        "fx": ic.fx, "fy": ic.fy, "cx": ic.ppx, "cy": ic.ppy, "genislik": ic.width, "yukseklik": ic.height,
        "depth_scale": depth_scale, "distorsiyon_modeli": str(ic.model), "distorsiyon": list(ic.coeffs),
        "cihaz": device.get_info(rs.camera_info.name),
        "firmware": device.get_info(rs.camera_info.firmware_version),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if abs(depth_scale - 0.001) > 1e-6:
        log.warning("depth_scale %.6f; derinlik PNG'leri ham birimde, kalibrasyon.json'daki ölçekle okunur", depth_scale)

    # IMU ayrı pipeline'da: video ile aynı pipeline'da frameset eşitlemesi IMU'yu geciktirebiliyor.
    imu_pipeline, imu_kayit = None, None
    if imu:
        imu_kayit = ImuKaydedici(dizin / "imu.csv")
        imu_config = rs.config()
        imu_config.enable_stream(rs.stream.gyro)
        imu_config.enable_stream(rs.stream.accel)
        imu_pipeline = rs.pipeline()
        try:
            imu_pipeline.start(imu_config, imu_kayit.geri_cagir)
        except RuntimeError as hata:
            log.warning("IMU açılamadı (%s); yalnızca RGB-D kaydedilecek", hata)
            imu_pipeline = None

    # İsteğe bağlı derinlik filtreleri (librealsense post-processing). Hizalanmış derinliğe uygulanır.
    filtreler = [rs.spatial_filter(), rs.temporal_filter(), rs.hole_filling_filter()] if filtre else []

    yazici = DiskYazici(dizin, ad)
    yazici.start()
    log.info("Kayıt başladı: %s (süre: %s, her %d. kare, filtre: %s, IMU: %s). Durdurmak için Ctrl+C",
             dizin, f"{sure:.0f} sn" if sure > 0 else "sınırsız", her, filtre, imu_pipeline is not None)
    baslangic = time.monotonic()
    kare_no = 0
    try:
        while not dur.is_set() and (sure <= 0 or time.monotonic() - baslangic < sure):
            # [örnekten] kareleri al, hizala, geçerliliği denetle, numpy'ye çevir
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)
            aligned_depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            if not aligned_depth_frame or not color_frame:
                continue
            kare_no += 1
            if kare_no <= isinma or (kare_no - isinma - 1) % her:  # otomatik pozlama otursun; seyreltme
                continue
            for f in filtreler:
                aligned_depth_frame = f.process(aligned_depth_frame)
            depth_image = np.asanyarray(aligned_depth_frame.get_data()).copy()
            color_image = np.asanyarray(color_frame.get_data()).copy()
            yazici.ekle(kare_no, color_frame.get_timestamp() / 1000.0, color_image, depth_image)
    finally:
        # [örnekten] pipeline.stop(); kuyruk ve dosyalar temiz kapatılır
        pipeline.stop()
        if imu_pipeline is not None:
            imu_pipeline.stop()
        if imu_kayit is not None:
            imu_kayit.kapat()
        yazici.bitir()
        log.info("Kayıt bitti: %d kare yazıldı, %d kare kuyruk dolu olduğu için atlandı, %d IMU örneği",
                 yazici.yazilan, yazici.atlanan, imu_kayit.sayi if imu_kayit else 0)
    return dizin


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    a = argparse.ArgumentParser(description="D435i ile ekransız RGB-D + IMU kaydı")
    a.add_argument("--cikti", type=Path, required=True, help="kayıt kök klasörü (altına seqNN açılır)")
    a.add_argument("--sure", type=float, default=0, help="saniye; 0 = Ctrl+C'ye kadar")
    a.add_argument("--her", type=int, default=1, help="her kaçıncı kare kaydedilsin")
    a.add_argument("--filtre", action="store_true", help="spatial, temporal ve hole filling filtrelerini aç")
    a.add_argument("--imu-yok", action="store_true", help="gyro/accel kaydetme")
    a.add_argument("--isinma", type=int, default=30, help="baştaki atlanacak kare sayısı (otomatik pozlama)")
    ayar = a.parse_args(argv)
    ayar.cikti.mkdir(parents=True, exist_ok=True)
    kaydet(ayar.cikti, ayar.sure, max(1, ayar.her), ayar.filtre, not ayar.imu_yok, max(0, ayar.isinma))
    return 0


if __name__ == "__main__":
    sys.exit(main())
